"""Offline SaySee inference pipeline on PE-Core-G/14-448.

Stages (all resumable):
  1. extract test features (Synthbuster / WildRF / BFree, five 448 crops, bf16)
  2. score Say-only (raw generation direction)
  3. extract See reference features (Fig. 3 format / type / content)
  4. fit the three See families
  5. score Say+See

Every stage appends a timestamped line to g14/logs/saysee_pipeline_<stamp>.log and
re-uses existing feature memmaps/state files, so a killed run resumes.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

G14 = Path(__file__).resolve().parents[1]
ROOT = G14.parent
FEATURES = G14 / "artifacts" / "features"
W = G14 / "artifacts" / "say_direction_g14.pt"
SEE = G14 / "artifacts" / "see_g14_fig3.pt"
SEE_SCORES = "scores_see_fig3"
TESTS = ["synthbuster", "wildrf", "bfree"]
REFS = {
    "ref_format_fig3": ROOT / "work" / "manifests" / "ref_format_fig3.jsonl",
    "ref_type": ROOT / "work" / "manifests" / "ref_type.jsonl",
    "ref_content": ROOT / "work" / "manifests" / "ref_content.jsonl",
}
STAMP = time.strftime("%Y%m%d-%H%M%S")
LOG = G14 / "logs" / f"saysee_pipeline_{STAMP}.log"
DTYPE = os.environ.get("G14_SAYSEE_DTYPE", "bf16")
BATCH = int(os.environ.get("G14_SAYSEE_BATCH", "8"))
WORKERS = int(os.environ.get("G14_SAYSEE_WORKERS", "8" if os.name != "nt" else "2"))


def log(message: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(args: list[str], tag: str, retries: int = 1) -> None:
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    log("START " + tag)
    started = time.time()
    with LOG.open("a", encoding="utf-8") as handle:
        proc = subprocess.Popen([sys.executable, "-u", "-m", "g14.pe_g14.saysee_g14", *args],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env=env)
        tail = []
        assert proc.stdout is not None
        for line in proc.stdout:
            handle.write(line)
            tail.append(line.rstrip())
            if len(tail) > 8:
                tail.pop(0)
            if "img/s" in line:
                print(line.rstrip(), flush=True)
        code = proc.wait()
    if code != 0:
        if retries > 1:
            log(f"RETRY {tag} after exit={code} (resuming from checkpoint)")
            time.sleep(15)
            return run(args, tag, retries=retries - 1)
        log(f"FAILED {tag} exit={code}")
        raise SystemExit(f"{tag} failed with exit code {code}")
    log(f"DONE {tag} in {time.time()-started:.0f}s")


def extract(name: str, manifest: Path) -> None:
    run(["extract", "--manifest", str(manifest), "--name", name,
         "--out-dir", str(FEATURES), "--dtype", DTYPE,
         "--batch-size", str(BATCH), "--workers", str(WORKERS), "--skip-weight-hash"],
        f"extract {name}", retries=3)


def score(dataset: str, see: bool) -> Path:
    out = G14 / "artifacts" / (SEE_SCORES if see else "scores_raw") / dataset
    out.mkdir(parents=True, exist_ok=True)
    args = ["score", "--manifest", str(ROOT / "work" / "manifests" / f"{dataset}.jsonl"),
            "--features", str(FEATURES / f"{dataset}.z.npy"),
            "--w", str(W), "--output-dir", str(out)]
    if see:
        args += ["--see", str(SEE)]
    run(args, f"score {dataset} see={see}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SaySee G14 offline pipeline")
    parser.add_argument("--from", dest="start", choices=["all", "refs"],
                        default=os.environ.get("G14_SAYSEE_FROM", "all"),
                        help="all: tests then refs; refs: start at See reference extraction")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the planned stages and exit without loading the model")
    args = parser.parse_args(argv)
    G14.joinpath("logs").mkdir(parents=True, exist_ok=True)
    plan = []
    if args.start == "all":
        plan += [f"extract {d}" for d in TESTS] + [f"score {d} raw" for d in TESTS]
    plan += [f"extract {name}" for name in REFS] + ["fit-see"] + [f"score {d} see" for d in TESTS]
    log(f"pipeline start from={args.start} dtype={DTYPE} batch={BATCH} workers={WORKERS}")
    if args.dry_run:
        log("dry-run plan: " + " -> ".join(plan))
        return 0
    if not W.exists():
        run(["build-say", "--skip-weight-hash"], "build-say")

    if args.start == "all":
        for dataset in TESTS:
            extract(dataset, ROOT / "work" / "manifests" / f"{dataset}.jsonl")
        for dataset in TESTS:
            score(dataset, see=False)

    for name, manifest in REFS.items():
        extract(name, manifest)
    run(["fit-see", "--w", str(W),
         "--format-manifest", str(REFS["ref_format_fig3"]),
         "--format-features", str(FEATURES / "ref_format_fig3.z.npy"),
         "--type-manifest", str(REFS["ref_type"]),
         "--type-features", str(FEATURES / "ref_type.z.npy"),
         "--content-manifest", str(REFS["ref_content"]),
         "--content-features", str(FEATURES / "ref_content.z.npy"),
         "--output", str(SEE)], "fit-see")
    for dataset in TESTS:
        score(dataset, see=True)

    summary = {}
    for dataset in TESTS:
        item = {}
        for kind in ("scores_raw", SEE_SCORES):
            path = G14 / "artifacts" / kind / dataset / "summary.json"
            if path.exists():
                item[kind] = json.loads(path.read_text(encoding="utf-8"))
        summary[dataset] = item
    (G14 / "artifacts" / "saysee_g14_fig3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    log("pipeline complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
