"""Build See from reference features and score test sets with Say+See."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .constants import ARTIFACTS, MANIFESTS, REFS, RUNS
from .metrics import basic_metrics, group_metrics
from .see import build_family, correction

FAMILIES = ("format", "content", "type")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_see() -> dict:
    payload = torch.load(ARTIFACTS / "see_calibration.pt", map_location="cpu", weights_only=False)
    return payload


def fit_see(families: tuple[str, ...] = FAMILIES) -> dict:
    w_payload = torch.load(ARTIFACTS / "say_direction.pt", map_location="cpu", weights_only=False)
    w = w_payload["w"].numpy().astype(np.float64)

    specs = {
        "content": {"manifest": MANIFESTS / "ref_content.jsonl",
                    "features": REFS / "features" / "content.z.npy",
                    "reference": "__global__", "clip_offsets": True},
        "type": {"manifest": MANIFESTS / "ref_type.jsonl",
                 "features": REFS / "features" / "type.z.npy",
                 "reference": "photograph", "clip_offsets": True},
        "format": {"manifest": MANIFESTS / "ref_format.jsonl",
                   "features": REFS / "features" / "format.z.npy",
                   "reference": "1024_png", "clip_offsets": False},
    }
    built = {}
    for name in families:
        spec = specs[name]
        rows = _read_jsonl(spec["manifest"])
        z = np.load(spec["features"], mmap_mode="r")
        if z.shape[0] != len(rows):
            raise ValueError(f"{name}: feature rows {z.shape[0]} != manifest rows {len(rows)}")
        family = build_family(rows, np.asarray(z, dtype=np.float64), w,
                              family=name, reference=spec["reference"],
                              clip_offsets=spec["clip_offsets"])
        family["manifest_sha256"] = _sha(spec["manifest"])
        family["features_sha256"] = _sha(spec["features"])
        built[name] = family
    payload = {
        "schema_version": 1,
        "kind": "saysee_see_calibration",
        "w_sha256": w_payload.get("artifact_sha256", ""),
        "families": built,
        "notes": "offsets: format paired-within-original signed; type/content class-mean minus reference clipped at 0; temperature by condition-balanced NLL on val split",
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    out = ARTIFACTS / "see_calibration.pt"
    torch.save(payload, out)
    summary = {name: {**fam["diagnostics"], "reference": fam["reference"],
                      "offset_mode": fam["offset_mode"]}
               for name, fam in built.items()}
    summary["artifact_sha256"] = _sha(out)
    (ARTIFACTS / "see_calibration.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def score_dataset(dataset: str, use_see: bool = True) -> dict:
    items = _read_jsonl(MANIFESTS / f"{dataset}.jsonl")
    z_path = RUNS / dataset / f"{dataset}.z.npy"
    z = np.load(z_path, mmap_mode="r")
    if z.shape[0] != len(items):
        raise ValueError(f"{dataset}: z rows {z.shape[0]} != manifest {len(items)}")
    w_payload = torch.load(ARTIFACTS / "say_direction.pt", map_location="cpu", weights_only=False)
    w = w_payload["w"].numpy().astype(np.float64)
    raw = np.asarray(z, dtype=np.float64) @ w
    corrections = {name: np.zeros(len(items), dtype=np.float64) for name in FAMILIES}
    if use_see:
        see = load_see()
        for name in FAMILIES:
            _probs, offset = correction(see["families"][name], np.asarray(z, dtype=np.float64))
            corrections[name] = offset
    final = raw - sum(corrections.values())

    state = json.loads((RUNS / dataset / f"{dataset}.state.json").read_text(encoding="utf-8"))
    failed = set(state.get("failures", []))
    records = []
    out_dir = RUNS / dataset
    with (out_dir / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for i, item in enumerate(items):
            record = {
                "index": i, "dataset": dataset, "rel": item["rel"],
                "label": item["label"], "group": item["group"],
                "raw": float(raw[i]),
                "b_format": float(corrections["format"][i]),
                "b_type": float(corrections["type"][i]),
                "b_content": float(corrections["content"][i]),
                "score": float(final[i]),
                "decode_failed": i in failed,
            }
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    valid = [r for r in records if not r["decode_failed"]]
    summary = {
        "dataset": dataset,
        "images": len(records),
        "scored": len(valid),
        "decode_failed": len(records) - len(valid),
        "use_see": use_see,
        "overall": basic_metrics([r["label"] for r in valid], [r["score"] for r in valid]),
        "groups": group_metrics(valid),
        "raw_only": basic_metrics([r["label"] for r in valid], [r["raw"] for r in valid]),
        "correction_mean": {name: float(np.mean(corrections[name]))
                            for name in FAMILIES},
        "score_std": float(np.std([r["score"] for r in valid])),
        "w_artifact": str(ARTIFACTS / "say_direction.pt"),
        "see_artifact": str(ARTIFACTS / "see_calibration.pt") if use_see else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    return summary
