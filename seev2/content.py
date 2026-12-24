"""Verify the archived Qwen predictions and export a path-free Content A manifest."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

TOPICS = (
    "buildings and streets",
    "natural landscapes",
    "plants",
    "vehicles",
    "indoor scenes",
    "groups of people",
    "sky and textures",
    "portraits",
    "animals",
    "objects",
    "food",
)
HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_by_hash(path):
    result = {}
    for line in path.read_bytes().splitlines():
        record = json.loads(line)
        key = record["sha256"]
        require(
            re.fullmatch("[a-f0-9]{64}", key) and key not in result,
            f"Invalid or duplicate key in {path.name}",
        )
        result[key] = record
    return result


def references():
    with gzip.open(
        HERE / "references.csv.gz", "rt", encoding="utf-8-sig", newline=""
    ) as f:
        return {r["sha256"]: r for r in csv.DictReader(f)}


def export(source, dest):
    refs = references()
    snapshot = read_by_hash(source / "snapshot.jsonl")
    pred = read_by_hash(source / "predictions.jsonl")
    plan = read_by_hash(source / "planA_auto.jsonl")
    queue = read_by_hash(source / "review_queue.jsonl")
    ambiguous = read_by_hash(source / "ambiguous.jsonl")
    qc = json.loads((source / "qc.json").read_bytes())
    status = json.loads((source / "status.json").read_bytes())
    require(
        status["all_predicted"]
        and status["accepted"] is False
        and not (source / "review.json").exists(),
        "Expected original unreviewed batch",
    )
    require(
        len(snapshot) == status["labeled"] == 9424
        and snapshot.keys() == pred.keys() == qc.keys(),
        "Incomplete snapshot or predictions",
    )
    require(
        len(plan) == 6614 and plan.keys() <= pred.keys() <= refs.keys(),
        "Unmatched selection or missing reference",
    )
    require(
        len(queue) == status["review_queue"] and len(ambiguous) == status["ambiguous"],
        "Queue count mismatch",
    )
    require(
        queue.keys() <= pred.keys() and ambiguous.keys() <= queue.keys(),
        "Unknown review keys",
    )
    index = {h: i for i, h in enumerate(plan)}
    data = []
    for h, s in snapshot.items():
        r = refs[h]
        require(
            (s["origin"], s["bucket"], s["ref_id"])
            == (r["source"], r["pool"], r["ref_id"]),
            "Reference mismatch",
        )
        require(
            r["pool"] in ("fit", "val") and s["codec"] in ("JPEG", "PNG"),
            "Unexpected photo",
        )
        v = pred[h]
        letters = re.fullmatch(r"([A-K])\s*([A-K-])\s*([01])", v["raw"])
        require(letters, "Invalid model response")
        a, b, c = letters.groups()
        primary = TOPICS[ord(a) - 65]
        secondary = TOPICS[ord(b) - 65] if b not in ("-", a) else None
        require(
            (v["primary"], v["secondary"], v["ambiguous"])
            == (primary, secondary, c == "1"),
            "Parsed prediction mismatch",
        )
        dark = qc[h]
        require(0 <= dark <= 1, "Invalid dark fraction")
        review = bool(secondary or c == "1" or dark >= 0.8)
        require(
            review == (h in queue) and (c == "1") == (h in ambiguous),
            "Review flags disagree",
        )
        role = plan[h]["role"] if h in plan else None
        if h in plan:
            require(
                role in (("fit",) if r["pool"] == "fit" else ("tune", "eval")),
                "Split leakage",
            )
        for subset in (plan, queue, ambiguous):
            if h in subset:
                q = subset[h]
                require(
                    all(q[k] == v[k] for k in ("primary", "secondary", "ambiguous"))
                    and q["dark_fraction"] == dark
                    and q["needs_review"] == review
                    and q["bucket"] == s["bucket"]
                    and q["codec"] == s["codec"]
                    and q.get("role") == role,
                    "Inconsistent selection metadata",
                )
        data.append(
            dict(
                sha256=h,
                pool=r["pool"],
                codec=s["codec"],
                primary=primary,
                secondary=secondary,
                ambiguous=c == "1",
                dark_fraction=dark,
                needs_review=review,
                role=role,
                plan_index=index.get(h),
            )
        )
    selected = [x for x in data if x["role"]]
    counts = {
        k: dict(Counter(x["codec"] for x in selected if x["role"] == k))
        for k in ("fit", "tune", "eval")
    }
    require(
        counts == status["counts"]
        and sum(x["dark_fraction"] >= 0.8 for x in data) == status["dark"],
        "Counts disagree",
    )
    fit = {
        t: dict(
            Counter(
                x["codec"] for x in selected if x["role"] == "fit" and x["primary"] == t
            )
        )
        for t in TOPICS
    }
    require(
        fit == status["fit"] and set(status["targets"]) == set(TOPICS), "Topic mismatch"
    )
    payload = b"".join(
        (json.dumps(x, separators=(",", ":")) + "\n").encode() for x in data
    )
    summary = dict(
        model="qwen4-35b-a3b-compact",
        accepted=False,
        topics=TOPICS,
        counts=counts,
        fit=fit,
        fit_targets={t: int(status["targets"][t]) for t in TOPICS},
        snapshot=len(data),
        plan=len(plan),
        needs_review=len(queue),
        ambiguous=len(ambiguous),
        dark=status["dark"],
        selected_needs_review=sum(x["needs_review"] for x in selected),
        selected_cached=sum(
            bool(refs[x["sha256"]]["precache_index"]) for x in selected
        ),
        selected_val_outside_photo2510=sum(
            x["pool"] == "val" and refs[x["sha256"]]["selected_val"] != "1"
            for x in selected
        ),
        jsonl_sha256=hashlib.sha256(payload).hexdigest(),
        source_sha256={
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in [
                "snapshot.jsonl",
                "predictions.jsonl",
                "planA_auto.jsonl",
                "review_queue.jsonl",
                "ambiguous.jsonl",
                "status.json",
                "qc.json",
                "label.py",
                "balance.py",
                "compact.py",
                "previews.py",
            ]
        },
    )
    dest.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(
        filename=str(dest / "qwen_content.jsonl.gz"), mode="wb", mtime=0
    ) as f:
        f.write(payload)
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print("Verified", len(data), "predictions and", len(selected), "plan rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    export(args.source, args.out)
