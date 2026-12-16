"""Offline environment and identity check for the G14 adaptation.

Verifies: pinned vendor revision, checkpoint size, optional full SHA-256,
Model/PEText config availability, config/spec agreement, and reports paths.
Nothing is downloaded; no model weights are instantiated.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import spec


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--skip-hash", action="store_true")
    args = parser.parse_args(argv)
    report = {"weights_env": spec.WEIGHTS_ENV,
              "weights_default": str(spec.DEFAULT_WEIGHTS)}
    report["weights"] = spec.verify_weights(verify_hash=not args.skip_hash)
    spec._import_pe()  # inserts the pinned vendor checkout into sys.path
    spec.ensure_dda_path()
    from core.vision_encoder.config import PE_VISION_CONFIG, PE_TEXT_CONFIG
    report["vision_config_present"] = spec.MODEL_NAME in PE_VISION_CONFIG
    report["text_config_present"] = spec.MODEL_NAME in PE_TEXT_CONFIG
    vision = PE_VISION_CONFIG[spec.MODEL_NAME]
    text = PE_TEXT_CONFIG[spec.MODEL_NAME]
    report["vision_config"] = {"image_size": vision.image_size, "patch_size": vision.patch_size,
                               "width": vision.width, "layers": vision.layers,
                               "output_dim": vision.output_dim}
    report["text_config"] = {"context_length": text.context_length, "width": text.width,
                             "layers": text.layers, "output_dim": text.output_dim}
    if args.config:
        from pathlib import Path
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        pe = cfg["pe"]
        report["config"] = {"model_name": pe.get("model_name"),
                            "output_dim": pe.get("output_dim"),
                            "crop_size": cfg["training"].get("crop_size"),
                            "weights_sha256": pe.get("weights_sha256"),
                            "output_dir": cfg["training"].get("output_dir")}
        report["config_ok"] = (pe.get("model_name") == spec.MODEL_NAME
                               and int(pe.get("output_dim", 0)) == spec.FEATURE_DIM
                               and str(pe.get("weights_sha256", "")).lower() == spec.WEIGHTS_SHA256
                               and int(cfg["training"].get("crop_size", 0)) == spec.IMAGE_SIZE)
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            fp32_gb = spec.VISUAL_PARAMS * 4 / 1e9
            bf16_gb = spec.VISUAL_PARAMS * 2 / 1e9
            free_gb = free / 1e9
            report["gpu"] = {
                "name": torch.cuda.get_device_name(0),
                "total_gb": round(total / 1e9, 2), "free_gb": round(free_gb, 2),
                "visual_fp32_gb": round(fp32_gb, 2), "visual_bf16_gb": round(bf16_gb, 2),
                "fits_fp32_with_1.5gb_headroom": bool(free_gb >= fp32_gb + 1.5),
                "fits_bf16_with_1.5gb_headroom": bool(free_gb >= bf16_gb + 1.5),
            }
            if not report["gpu"]["fits_fp32_with_1.5gb_headroom"]:
                report["gpu_warning"] = ("FP32 G14 weights (7.53 GB) plus activations may OOM; "
                                         "close GPU apps or run inference with --dtype bf16.")
    except Exception as exc:
        report["gpu"] = {"error": str(exc)}
    report["ok"] = bool(report["vision_config_present"] and report["text_config_present"]
                        and report.get("config_ok", True))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
