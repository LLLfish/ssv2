"""SaySee-on-MoE-ViE pipeline (same tasks as the PE-G14 version)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parents[1]
BASE = ROOT / "g14" / "artifacts_moevie_rgb_v2"
FEATURES = BASE / "features"
W = BASE / "say_direction_moevie.pt"
SEE = BASE / "see_moevie_fig3.pt"
SEE_SCORES = "scores_see_fig3"
TESTS = ["synthbuster", "wildrf", "bfree"]
REFS = ["ref_format_fig3", "ref_type", "ref_content"]
STAMP = time.strftime("%Y%m%d-%H%M%S")
LOG_DIR = ROOT / "g14" / "logs"
LOG = LOG_DIR / f"saysee_moevie_{STAMP}.log"
DTYPE = os.environ.get("G14_MOE_DTYPE", "bf16")
BATCH = int(os.environ.get("G14_MOE_BATCH", "2"))
WORKERS = int(os.environ.get("G14_MOE_WORKERS", "8" if os.name != "nt" else "2"))
DEVICE = os.environ.get("G14_MOE_DEVICE", "cuda:0")


def log(message: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(args: list[str], tag: str, retries: int = 1) -> None:
    environment = dict(os.environ)
    environment.setdefault("PYTHONIOENCODING", "utf-8")
    log("START " + tag)
    started = time.time()
    with LOG.open("a", encoding="utf-8") as handle:
        process = subprocess.Popen([sys.executable, "-u", "-m", "g14.moevie.saysee_moevie", *args],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", env=environment)
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            if "img/s" in line:
                print(line.rstrip(), flush=True)
        code = process.wait()
    if code != 0:
        if retries > 1:
            log(f"RETRY {tag} after exit={code}")
            time.sleep(15)
            return run(args, tag, retries=retries - 1)
        log(f"FAILED {tag} exit={code}")
        raise SystemExit(f"{tag} failed with exit code {code}")
    log(f"DONE {tag} in {time.time()-started:.0f}s")


def common() -> list[str]:
    return ["--device", DEVICE, "--skip-weight-hash"]


def extract(name: str) -> None:
    run(["extract", *common(), "--manifest", str(ROOT / "work" / "manifests" / f"{name}.jsonl"),
         "--name", name, "--out-dir", str(FEATURES), "--dtype", DTYPE,
         "--batch-size", str(BATCH), "--workers", str(WORKERS)],
        f"extract {name}", retries=3)


def score(dataset: str, see: bool) -> None:
    out = BASE / (SEE_SCORES if see else "scores_raw") / dataset
    out.mkdir(parents=True, exist_ok=True)
    args = ["score", "--manifest", str(ROOT / "work" / "manifests" / f"{dataset}.jsonl"),
            "--features", str(FEATURES / f"{dataset}.z.npy"), "--w", str(W),
            "--output-dir", str(out)]
    if see:
        args += ["--see", str(SEE)]
    run(args, f"score {dataset} see={see}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SaySee on MoE-ViE-H14-448")
    parser.add_argument("--from", dest="start", choices=["all", "refs"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    plan = []
    if args.start == "all":
        plan.append("build-say")
        plan += [f"extract {d}" for d in TESTS] + [f"score {d} raw" for d in TESTS]
    plan += [f"extract {name}" for name in REFS] + ["fit-see"] + [f"score {d} see" for d in TESTS]
    log(f"moevie pipeline start from={args.start} dtype={DTYPE} batch={BATCH} workers={WORKERS} device={DEVICE}")
    if args.dry_run:
        log("dry-run plan: " + " -> ".join(plan))
        return 0
    if args.start == "all":
        if not W.exists():
            BASE.mkdir(parents=True, exist_ok=True)
            run(["build-say", *common(), "--output", str(W)], "build-say")
        for dataset in TESTS:
            extract(dataset)
        for dataset in TESTS:
            score(dataset, see=False)
    for name in REFS:
        extract(name)
    run(["fit-see", "--w", str(W),
         "--format-manifest", str(ROOT / "work" / "manifests/ref_format_fig3.jsonl"),
         "--format-features", str(FEATURES / "ref_format_fig3.z.npy"),
         "--type-manifest", str(ROOT / "work" / "manifests/ref_type.jsonl"),
         "--type-features", str(FEATURES / "ref_type.z.npy"),
         "--content-manifest", str(ROOT / "work" / "manifests/ref_content.jsonl"),
         "--content-features", str(FEATURES / "ref_content.z.npy"),
         "--output", str(SEE)], "fit-see")
    for dataset in TESTS:
        score(dataset, see=True)
    summary = {}
    for dataset in TESTS:
        item = {}
        for kind in ("scores_raw", SEE_SCORES):
            path = BASE / kind / dataset / "summary.json"
            if path.exists():
                item[kind] = json.loads(path.read_text(encoding="utf-8"))
        summary[dataset] = item
    (BASE / "saysee_moevie_fig3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("moevie pipeline complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
