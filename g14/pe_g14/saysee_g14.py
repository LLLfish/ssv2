"""SaySee pipeline for the PE-Core-G/14-448 backbone.

Subcommands
  build-say : encode the 422 condition-paired prompts with the G14 text tower
              and build the generation direction w (Eq. 4-5, 1280-d).
  extract   : five native 448 crops -> resumable (N,1280) feature memmap.
  fit-see   : fit the three See families from reference features + manifest.
  score     : project features on w, optionally apply See, report AUROC/AP.

All steps are local-only; the backbone loader verifies the pinned checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def _default_workers() -> int:
    """Ubuntu/Linux hosts can sustain many decode workers; keep Windows modest."""
    return int(os.environ.get("G14_WORKERS", "8" if os.name != "nt" else "2"))


def _mp_context(workers: int):
    # fork is the fast default on Linux; spawn is required on Windows.
    return None if os.name != "nt" else ("spawn" if workers else None)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, __version__ as pillow_version
from PIL import features as pillow_features

from . import spec
from .data import ManifestCropDataset, format_condition, read_jsonl
from .imaging import encode_crops

SAYSEE_SRC = spec.SAYSEE_ROOT / "src"
if str(SAYSEE_SRC) not in sys.path:
    sys.path.insert(0, str(SAYSEE_SRC))


def _sha(path: Path) -> str:
    return spec.sha256_file(path)


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


FORMAT_PREPROCESS = "format-rgb-resize-codec-roundtrip-then-5-native-448-v1"


def _format_identity(manifest: Path, rows: list[dict]) -> dict:
    source_files = {}
    for row in rows:
        path = row["path"]
        if path not in source_files:
            try:
                source_files[path] = _sha(Path(path))
            except OSError:
                source_files[path] = None
    return {
        "preprocess": FORMAT_PREPROCESS,
        "manifest_sha256": _sha(manifest),
        "sources_sha256": hashlib.sha256(json.dumps(source_files, sort_keys=True).encode()).hexdigest(),
        "pillow": pillow_version,
        "codecs": {codec: pillow_features.version(codec)
                   for codec in ("jpg", "zlib", "webp", "avif")
                   if codec in pillow_features.get_supported()},
        "backbone": {"model_name": spec.MODEL_NAME, "weights_sha256": spec.WEIGHTS_SHA256,
                     "feature_dim": spec.FEATURE_DIM},
    }


def _reference_data(name: str, manifest: Path, features: Path, reference: str) -> tuple:
    rows = read_jsonl(manifest)
    z = np.asarray(np.load(features, mmap_mode="r"), dtype=np.float64)
    if z.shape != (len(rows), spec.FEATURE_DIM):
        raise ValueError(f"{name}: feature matrix {z.shape} does not match manifest {len(rows)}")
    state_path = features.with_suffix("").with_suffix(".state.json")
    if not state_path.is_file():
        raise ValueError(f"{name}: missing extraction state {state_path}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("completed") != len(rows):
        raise ValueError(f"{name}: incomplete extraction in {state_path}")
    pixel_protocol = getattr(spec, "PIXEL_PROTOCOL", None)
    if pixel_protocol and state.get("pixel_protocol") != pixel_protocol:
        raise ValueError(f"{name}: image preprocessing differs; rebuild features")
    identity = None
    if name == "format":
        if any(format_condition(row) != row["condition"] or row.get("family") != "format"
               for row in rows):
            raise ValueError("format fitting requires explicit format reference rows")
        identity = _format_identity(manifest, rows)
        if state.get("format_identity") != identity:
            raise ValueError(f"{name}: stale or mismatched format features; extract into a new cache")

    keep = np.isfinite(z).all(axis=1) & np.any(z != 0, axis=1)
    failures = state["failures"]
    if any(type(index) is not int or not 0 <= index < len(rows) for index in failures):
        raise ValueError(f"{name}: invalid failed row index in {state_path}")
    keep[failures] = False
    if name == "format":
        failed_originals = {row["ref_id"] for row, valid in zip(rows, keep) if not valid}
        keep &= [row["ref_id"] not in failed_originals for row in rows]

    retained = [row for row, valid in zip(rows, keep) if valid]
    conditions = {row["condition"] for row in rows}
    if not conditions or any(
        {row["condition"] for row in retained if row["split"] == split} != conditions
        for split in ("fit", "val")
    ):
        raise ValueError(f"{name}: insufficient valid references in a fit/val condition")
    if reference != "__global__" and reference not in conditions:
        raise ValueError(f"{name}: no rows for reference condition {reference}")
    if name == "format":
        paired = {}
        for row in retained:
            values = paired.setdefault((row["split"], row["ref_id"]), set())
            if row["condition"] in values:
                raise ValueError(f"format: duplicate condition for reference {row['ref_id']}")
            values.add(row["condition"])
        if any(values != conditions for values in paired.values()):
            raise ValueError("format: each retained original must cover the full condition grid")
    return retained, z[keep], identity, int((~keep).sum())


def _compute_directions(embeddings: torch.Tensor, prompt_spec: dict) -> dict:
    pairs = prompt_spec["pairs"]
    gbar = torch.stack([F.normalize(embeddings[p["gen"]].mean(dim=0), dim=-1) for p in pairs])
    rbar = torch.stack([F.normalize(embeddings[p["real"]].mean(dim=0), dim=-1) for p in pairs])
    nbar = {t: F.normalize(embeddings[idx].mean(dim=0), dim=-1)
            for t, idx in prompt_spec["generator_index"].items()}
    per_type = {}
    d = []
    for i, pair in enumerate(pairs):
        mixed = F.normalize(0.5 * gbar[i] + 0.5 * nbar[pair["type"]], dim=-1)
        d_i = mixed - rbar[i]
        d.append(d_i)
        per_type.setdefault(pair["type"], []).append(d_i)
    d = torch.stack(d)
    type_means = [torch.stack(per_type[t]).mean(dim=0) for t, _ in
                  __import__("saysee.prompts", fromlist=["IMAGE_TYPES"]).IMAGE_TYPES]
    w = torch.stack(type_means).mean(dim=0)
    mp = prompt_spec["minimal_pair"]
    return {"gbar": gbar, "rbar": rbar, "d": d, "w": w,
            "w_minimal_pair": embeddings[mp["gen"]] - embeddings[mp["real"]],
            "nbar": nbar, "type_means": torch.stack(type_means)}


def cmd_build_say(args) -> int:
    from saysee.prompts import build_spec

    prompt_spec = build_spec()
    device = args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    text, tokenizer, meta = spec.load_text(device=device, verify_hash=not args.skip_weight_hash)
    try:
        embeddings = spec.encode_texts(prompt_spec["texts"], text, tokenizer, device=device)
    finally:
        del text
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if embeddings.shape[1] != spec.FEATURE_DIM:
        raise ValueError(f"text embedding dim {embeddings.shape[1]} != {spec.FEATURE_DIM}")
    directions = _compute_directions(embeddings, prompt_spec)
    payload = {
        "schema_version": 1,
        "kind": "saysee_g14_say_direction",
        "backbone": {"model_name": spec.MODEL_NAME, "weights_sha256": spec.WEIGHTS_SHA256,
                     "image_size": spec.IMAGE_SIZE, "feature_dim": spec.FEATURE_DIM,
                     "text_context_length": spec.TEXT_CONTEXT_LENGTH},
        "texts": prompt_spec["texts"], "pairs": prompt_spec["pairs"],
        "generator_index": prompt_spec["generator_index"],
        "minimal_pair": prompt_spec["minimal_pair"], "meta": prompt_spec["meta"],
        "text_embeddings": embeddings, **directions,
        "aggregation": "per-prompt L2; group mean; group L2; Eq.(4) mix L2; Eq.(5) equal type/content weights",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    _atomic_json(args.output.with_suffix(".json"), {
        "artifact": str(args.output), "sha256": _sha(args.output),
        "texts": len(prompt_spec["texts"]), "pairs": len(prompt_spec["pairs"]),
        "w_norm": float(payload["w"].norm()),
        "backbone": payload["backbone"],
    })
    print(json.dumps({"output": str(args.output), "sha256": _sha(args.output),
                      "w_norm": float(payload["w"].norm())}, indent=2))
    return 0


def cmd_extract(args) -> int:
    rows = read_jsonl(args.manifest)
    n = len(rows)
    dataset = ManifestCropDataset(rows, five=True)
    identity = None
    if any(dataset.conditions):
        Image.init()
        if any("_avif" in condition for condition in dataset.conditions if condition) and "AVIF" not in Image.SAVE:
            raise ValueError("this manifest requires a Pillow build with AVIF encoding")
        identity = _format_identity(args.manifest, rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    z_path = args.out_dir / f"{args.name}.z.npy"
    state_path = args.out_dir / f"{args.name}.state.json"
    meta_path = args.out_dir / f"{args.name}.meta.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
        "completed": 0, "failures": [], "seconds": 0.0}
    provenance = {"format_identity": identity, "encoder_dtype": args.dtype} if identity else {}
    pixel_protocol = getattr(spec, "PIXEL_PROTOCOL", None)
    if pixel_protocol:
        provenance.update(pixel_protocol=pixel_protocol, manifest_sha256=_sha(args.manifest))
    if provenance:
        if (z_path.exists() or state_path.exists()) and any(
            state.get(key) != value for key, value in provenance.items()
        ):
            raise ValueError(f"{args.name}: stale or mismatched format cache; use a new --name/--out-dir")
        if not 0 <= state["completed"] <= n or (state["completed"] and not z_path.exists()):
            raise ValueError(f"{args.name}: inconsistent format extraction state")
        if not state_path.exists():
            _atomic_json(state_path, {**state, **provenance})
    if z_path.exists():
        z = np.load(z_path, mmap_mode="r+")
        if z.shape != (n, spec.FEATURE_DIM):
            raise ValueError(f"existing memmap {z.shape} != {(n, spec.FEATURE_DIM)}")
    else:
        z = np.lib.format.open_memmap(z_path, mode="w+", dtype=np.float32,
                                      shape=(n, spec.FEATURE_DIM))
    if state["completed"] >= n:
        print(json.dumps({"name": args.name, "completed": n, "skipped": True}))
        return 0
    device = args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    encoder = spec.load_visual(device=device, verify_hash=not args.skip_weight_hash,
                               dtype=args.dtype)
    from torch.utils.data import DataLoader, Subset
    indices = list(range(state["completed"], n))
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers,
                        pin_memory=(os.name != "nt"),
                        persistent_workers=args.workers > 0,
                        prefetch_factor=6 if args.workers else None,
                        multiprocessing_context=_mp_context(args.workers))
    started = time.time() - float(state.get("seconds", 0.0))
    done, failures = state["completed"], list(state["failures"])
    last_flush = time.time()
    for step, (idxs, crops, ok) in enumerate(loader):
        idx_list = idxs.tolist(); ok_list = [bool(v) for v in ok.tolist()]
        pos = [j for j, flag in enumerate(ok_list) if flag]
        if pos:
            feats = encode_crops(encoder, crops[pos], device=device).cpu().numpy()
            for row, idx in enumerate([idx_list[j] for j in pos]):
                z[idx] = feats[row]
        failures.extend(i for i, flag in zip(idx_list, ok_list) if not flag)
        done = max(idx_list) + 1
        if step % args.flush_batches == 0:
            z.flush()
            _atomic_json(state_path, {"completed": done, "failures": failures,
                                      "seconds": time.time() - started, **provenance})
        if step % args.log_every == 0:
            print(f"[{args.name}] {done}/{n} imgs  {done / max(time.time() - started, 1e-6):.1f} img/s",
                  flush=True)
    z.flush()
    elapsed = time.time() - started
    _atomic_json(state_path, {"completed": done, "failures": failures, "seconds": elapsed,
                              **provenance})
    _atomic_json(meta_path, {"name": args.name, "items": n, "completed": done,
                             "failures": len(failures), "seconds": round(elapsed, 1),
                             "img_per_s": round(n / max(elapsed, 1e-6), 2),
                             "batch_size": args.batch_size, "workers": args.workers,
                             **provenance,
                             "contract": "5-native-448-crops;PE-mean-std-0.5;per-crop-L2;mean;fp32",
                             "backbone": {"model_name": spec.MODEL_NAME,
                                          "weights_sha256": spec.WEIGHTS_SHA256}})
    print(json.dumps({"name": args.name, "completed": done, "failures": len(failures),
                      "seconds": round(elapsed, 1)}, indent=2))
    return 0


def cmd_fit_see(args) -> int:
    from saysee.see import build_family
    w_payload = torch.load(args.w, map_location="cpu", weights_only=False)
    w = w_payload["w"].numpy().astype(np.float64)
    if w.shape != (spec.FEATURE_DIM,):
        raise ValueError(f"w dim {w.shape} != ({spec.FEATURE_DIM},)")
    families = {}
    specs = {
        "format": (args.format_manifest, args.format_features, args.reference_format, False),
        "type": (args.type_manifest, args.type_features, args.reference_type, True),
        "content": (args.content_manifest, args.content_features, args.reference_content, True),
    }
    for name, (manifest, features, reference, clip) in specs.items():
        rows, z, identity, excluded = _reference_data(name, manifest, features, reference)
        families[name] = build_family(rows, z, w, family=name, reference=reference,
                                      clip_offsets=clip)
        families[name]["diagnostics"]["excluded_rows"] = excluded
        if identity:
            families[name]["format_identity"] = identity
        families[name]["manifest_sha256"] = _sha(manifest)
        families[name]["features_sha256"] = _sha(features)
        print(name, families[name]["diagnostics"], flush=True)
    payload = {"schema_version": 1, "kind": "saysee_g14_see_calibration",
               "protocol": "g14-448-see", "w_artifact_sha256": _sha(args.w),
               "families": families}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(json.dumps({"output": str(args.output), "sha256": _sha(args.output),
                      "families": {k: v["diagnostics"] for k, v in families.items()}}, indent=2))
    return 0


def cmd_score(args) -> int:
    from saysee.see import correction
    rows = read_jsonl(args.manifest)
    z = np.asarray(np.load(args.features, mmap_mode="r"), dtype=np.float64)
    if z.shape != (len(rows), spec.FEATURE_DIM):
        raise ValueError("feature matrix does not match manifest")
    w = torch.load(args.w, map_location="cpu", weights_only=False)["w"].numpy().astype(np.float64)
    raw = z @ w
    total = np.zeros(len(rows), dtype=np.float64)
    if args.see:
        see = torch.load(args.see, map_location="cpu", weights_only=False)
        for name in ("format", "type", "content"):
            _, off = correction(see["families"][name], z)
            total += off
            print(name, "correction mean", round(float(off.mean()), 5))
    final = raw - total
    from sklearn.metrics import average_precision_score, roc_auc_score
    state_path = args.features.with_suffix("").with_suffix(".state.json")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("completed") != len(rows):
        raise ValueError(f"incomplete extraction: {state_path}")
    pixel_protocol = getattr(spec, "PIXEL_PROTOCOL", None)
    if pixel_protocol and state.get("pixel_protocol") != pixel_protocol:
        raise ValueError("feature image preprocessing differs; rebuild features")
    if "manifest_sha256" in state and state["manifest_sha256"] != _sha(args.manifest):
        raise ValueError("feature manifest differs from scoring manifest")
    failures = state["failures"]
    if any(type(i) is not int or not 0 <= i < len(rows) for i in failures):
        raise ValueError("invalid feature failure index")
    valid = np.isfinite(z).all(axis=1) & np.any(z != 0, axis=1)
    valid[failures] = False
    labels = np.array([r["label"] for r in rows])
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("expected binary labels")
    result = {"protocol": spec.MODEL_NAME, "images": len(rows), "valid_images": int(valid.sum()),
              "excluded_indices": np.flatnonzero(~valid).tolist(),
              "use_see": bool(args.see), "w": str(args.w)}
    if len(np.unique(labels[valid])) > 1:
        bacc = None
        if args.threshold is not None:
            pred = final > args.threshold
            real, fake = valid & (labels == 0), valid & (labels == 1)
            bacc = float(((pred[fake].mean() + (1 - pred[real].mean()))) / 2)
        result["overall"] = {"auroc": float(roc_auc_score(labels[valid], final[valid])),
                             "ap": float(average_precision_score(labels[valid], final[valid])),
                             "bacc": bacc, "threshold": args.threshold}
        result["raw_only"] = {"auroc": float(roc_auc_score(labels[valid], raw[valid])),
                              "ap": float(average_precision_score(labels[valid], raw[valid]))}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for i, row in enumerate(rows):
            handle.write(json.dumps({"index": i, "path": row.get("path", ""),
                                     "label": int(row["label"]), "group": row.get("group", "all"),
                                     "decode_failed": not bool(valid[i]),
                                     "raw": float(raw[i]) if valid[i] else None,
                                     "correction": float(total[i]) if valid[i] else None,
                                     "score": float(final[i]) if valid[i] else None}, ensure_ascii=False) + "\n")
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SaySee with PE-Core-G/14-448")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--skip-weight-hash", action="store_true")

    p = sub.add_parser("build-say", parents=[common])
    p.add_argument("--output", type=Path,
                   default=spec.SAYSEE_ROOT / "g14" / "artifacts" / "say_direction_g14.pt")
    p.set_defaults(func=cmd_build_say)

    p = sub.add_parser("extract", parents=[common])
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out-dir", type=Path,
                   default=spec.SAYSEE_ROOT / "g14" / "artifacts" / "features")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=_default_workers())
    p.add_argument("--flush-batches", type=int, default=5)
    p.add_argument("--log-every", type=int, default=10)
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("fit-see")
    p.add_argument("--w", type=Path, required=True)
    p.add_argument("--format-manifest", type=Path, required=True)
    p.add_argument("--format-features", type=Path, required=True)
    p.add_argument("--type-manifest", type=Path, required=True)
    p.add_argument("--type-features", type=Path, required=True)
    p.add_argument("--content-manifest", type=Path, required=True)
    p.add_argument("--content-features", type=Path, required=True)
    p.add_argument("--reference-format", default="1024_png")
    p.add_argument("--reference-type", default="photograph")
    p.add_argument("--reference-content", default="__global__")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_fit_see)

    p = sub.add_parser("score")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--w", type=Path, required=True)
    p.add_argument("--see", type=Path, default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
