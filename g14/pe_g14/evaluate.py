"""Frozen G14 encoder + trained FP32 linear head inference over a manifest.

Manifest rows must contain path and label (0 real, 1 fake); group is optional.
The 448 center crop matches the training view. Writes per-image scores and a
summary with overall / per-group AUROC, AP and fixed-threshold bAcc.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import spec
from .data import ManifestCropDataset, read_jsonl
from .imaging import encode_single


def _sha(path: Path) -> str:
    return spec.sha256_file(path)


def _load_head(path: Path, *, allow_incomplete: bool):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    schema = payload.get("schema_version")
    if schema not in (1, 2):
        raise ValueError("Unsupported checkpoint schema")
    if schema == 2:
        kind = payload.get("checkpoint_kind")
        if kind != "final" and not allow_incomplete:
            raise ValueError(f"Checkpoint kind {kind!r} requires --allow-incomplete")
        progress = payload.get("progress", {})
        if kind == "final" and not progress.get("epoch_complete", False):
            raise ValueError("Final checkpoint is not epoch-complete")
    elif int(payload.get("completed_epoch", 0)) < 1:
        raise ValueError("Schema-1 checkpoint has not completed an epoch")
    metadata = payload.get("metadata", {})
    pe_meta = metadata.get("pe_metadata", {})
    if pe_meta.get("model_name") != spec.MODEL_NAME:
        raise ValueError(f"Checkpoint backbone {pe_meta.get('model_name')!r} != {spec.MODEL_NAME}")
    if pe_meta.get("weights_sha256") != spec.WEIGHTS_SHA256:
        raise ValueError("Checkpoint PE weight digest does not match the pinned G14 checkpoint")
    head = payload.get("head_state_dict")
    if not isinstance(head, dict) or tuple(head["weight"].shape) != (1, spec.FEATURE_DIM):
        raise ValueError("Checkpoint linear head shape is not [1,1280]")
    return payload


def _metrics(labels, scores) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels = np.asarray(labels); scores = np.asarray(scores)
    out = {"n": int(len(labels)), "real": int((labels == 0).sum()),
           "fake": int((labels == 1).sum())}
    if len(np.unique(labels)) < 2:
        return {**out, "auroc": None, "ap": None, "bacc_at_zero": None}
    pred = scores >= 0.0
    real, fake = labels == 0, labels == 1
    fpr = float(pred[real].mean()) if real.any() else None
    tpr = float(pred[fake].mean()) if fake.any() else None
    out.update({
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "bacc_at_zero": float((tpr + (1 - fpr)) / 2) if tpr is not None and fpr is not None else None,
        "fpr_at_zero": fpr, "tpr_at_zero": tpr,
    })
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="G14 linear-head inference")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("G14_WORKERS", "8" if os.name != "nt" else "2")))
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--skip-weight-hash", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    spec.ensure_dda_path()
    from training.pe.model import FrozenPELinear

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    started = time.time()
    checkpoint = spec.weights_path()
    encoder = spec.load_visual(weights_path=checkpoint, device=device,
                               verify_hash=not args.skip_weight_hash, dtype=args.dtype)
    model = FrozenPELinear(encoder, output_dim=encoder.output_dim,
                           seed=42, encoder_precision="fp32").to(device)
    payload = _load_head(args.checkpoint, allow_incomplete=args.allow_incomplete)
    model.head.load_state_dict(payload["head_state_dict"], strict=True)
    model.eval()

    rows = []
    for path in args.manifest:
        part = read_jsonl(path)
        for row in part:
            if "path" not in row or "label" not in row:
                raise ValueError(f"manifest row missing path/label: {path}")
            rows.append(row)
    if args.max_items:
        rows = rows[:args.max_items]
    manifest_sha = _sha(args.manifest[0]) if len(args.manifest) == 1 else hashlib.sha256(
        "".join(_sha(p) for p in args.manifest).encode()).hexdigest()

    dataset = ManifestCropDataset(rows, five=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=(os.name != "nt"),
                        persistent_workers=args.workers > 0,
                        prefetch_factor=6 if args.workers else None,
                        multiprocessing_context=(None if os.name != "nt" else ("spawn" if args.workers else None)))
    scores = np.zeros(len(rows), dtype=np.float64)
    failures = []
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    for indices, images, ok in loader:
        good = ok.bool()
        pos = torch.nonzero(good, as_tuple=False).squeeze(1)
        if len(pos):
            feats = encode_single(model.encoder, images[pos], device=device)
            logits = model.head(feats).squeeze(-1).detach().cpu().numpy()
            for j, idx in enumerate(indices[pos].tolist()):
                scores[idx] = float(logits[j])
        failures.extend(int(i) for i, flag in zip(indices.tolist(), ok.tolist()) if not flag)

    valid = [i for i in range(len(rows)) if i not in set(failures)]
    labels = [rows[i]["label"] for i in valid]
    result = {
        "protocol": "g14-linear-448-center-crop",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha(args.checkpoint),
        "manifest_sha256": manifest_sha,
        "backbone": {"model_name": spec.MODEL_NAME, "weights_sha256": spec.WEIGHTS_SHA256,
                     "image_size": spec.IMAGE_SIZE, "feature_dim": spec.FEATURE_DIM},
        "images": len(rows), "scored": len(valid), "decode_failed": len(failures),
        "overall": _metrics(labels, [scores[i] for i in valid]),
        "groups": {},
        "runtime": {"seconds": round(time.time() - started, 1),
                    "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0},
    }
    groups = sorted({rows[i].get("group", "all") for i in valid})
    for group in groups:
        idx = [i for i in valid if rows[i].get("group", "all") == group]
        result["groups"][group] = _metrics([rows[i]["label"] for i in idx], [scores[i] for i in idx])

    out_dir = args.output_dir or (args.checkpoint.parent / "evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for i, row in enumerate(rows):
            handle.write(json.dumps({"index": i, "path": row["path"],
                                     "label": row["label"], "group": row.get("group", "all"),
                                     "score": float(scores[i]), "decode_failed": i in set(failures)},
                                    ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
