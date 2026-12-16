"""SaySee on MoE-ViE-H14-448.

Reuses the tested PE SaySee CLI (g14.pe_g14.saysee_g14) by swapping its
backbone hooks: the CLI logic, resumable extraction, See fitting and scoring
are identical, only feature_dim (1024) and the image/text encoders change.

Run with:
    CUDA_VISIBLE_DEVICES=1 python -m g14.moevie.saysee_moevie <subcommand> ...
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REPO = Path(os.environ.get("MOEVIE_REPO", ROOT / "vendor/moe_vie-main"))
CKPT = Path(os.environ.get("MOEVIE_CKPT", ROOT / "weights/moe_vie/MoEViE-H14-448.pt"))
MODEL_NAME = "MoEViE-H14-448"
FEATURE_DIM = 1024
IMAGE_SIZE = 448
TEXT_CONTEXT_LENGTH = 144
WEIGHTS_IDENTITY = "facebook/MoEViE-H14-448@9c5a613df3855620dd3ac9c1eeef3de65962d90a"
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

_BUNDLE = None


def load_backend(device: str = "cuda"):
    global _BUNDLE
    if _BUNDLE is not None:
        return _BUNDLE
    sys.path.insert(0, str(REPO / "src"))
    from dataclasses import asdict
    from open_clip import get_tokenizer
    from open_clip.factory import get_model_config
    from open_clip.model import CLIP, set_model_preprocess_cfg
    from open_clip.transform import PreprocessCfg, image_transform_v2, merge_preprocess_dict

    torch.set_default_dtype(torch.bfloat16)
    cfg = get_model_config(MODEL_NAME)
    with torch.device("meta"):
        model = CLIP(**cfg, cast_dtype=torch.bfloat16)
    payload = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=True)
    state = payload["state_dict"] if "state_dict" in payload else payload
    state.pop("text.transformer.embeddings.position_ids", None)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"MoE checkpoint mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")
    for module in model.modules():
        mask = getattr(module, "attn_mask", None)
        if isinstance(mask, torch.Tensor) and mask.device.type == "meta":
            size = mask.shape[-1]
            causal = torch.triu(torch.full((size, size), float("-inf"), dtype=torch.bfloat16), diagonal=1)
            module.attn_mask = causal
    force = {"patch_size": 14, "size_range": (448, 448), "center_crop": True,
             "window_size": 1, "mean": MEAN, "std": STD}
    set_model_preprocess_cfg(model, merge_preprocess_dict(asdict(PreprocessCfg()), force))
    transform = image_transform_v2(PreprocessCfg(**model.visual.preprocess_cfg))
    model = model.to(device).eval()
    torch.set_default_dtype(torch.float32)
    _BUNDLE = {"model": model, "transform": transform, "tokenizer": get_tokenizer(MODEL_NAME),
               "device": device}
    return _BUNDLE


def encode_crops(bundle, crops: torch.Tensor, device: str = "cuda") -> torch.Tensor:
    from open_clip import image_to_device
    model, transform = bundle["model"], bundle["transform"]
    batch, views = crops.shape[0], crops.shape[1]
    # ManifestCropDataset returns PE-normalized values in [-1, 1].
    arr = crops.detach().float().add(1).mul(127.5).clamp(0, 255).round().to(torch.uint8)
    arr = arr.permute(0, 1, 3, 4, 2).cpu().numpy()
    items = []
    for b in range(batch):
        for k in range(views):
            items.append((transform(Image.fromarray(arr[b, k])), b * views + k))
    packed, _ = transform.collate_fn(items)
    packed = image_to_device(packed, device, torch.float32, mean=MEAN, std=STD)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        feats = model.encode_image(packed, normalize=True)
    feats = feats.float().reshape(batch, views, -1)
    return feats.mean(dim=1)


def load_visual(device: str = "cuda", verify_hash: bool = True, dtype: str = "bf16"):
    return load_backend(device)


def load_text(device: str = "cuda", verify_hash: bool = True):
    bundle = load_backend(device)
    return bundle["model"], bundle["tokenizer"], {}


def encode_texts(texts, text_model, tokenizer, device: str = "cuda", batch_size: int = 32):
    out = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        tokens = tokenizer(chunk).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            emb = text_model.encode_text(tokens, normalize=True)
        out.append(emb.float().cpu())
    return torch.cat(out)


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def install() -> None:
    """Patch the PE SaySee CLI with the MoE-ViE backbone."""
    import g14.pe_g14.saysee_g14 as base

    shim = types.SimpleNamespace(
        FEATURE_DIM=FEATURE_DIM, MODEL_NAME=MODEL_NAME, WEIGHTS_SHA256=WEIGHTS_IDENTITY,
        IMAGE_SIZE=IMAGE_SIZE, TEXT_CONTEXT_LENGTH=TEXT_CONTEXT_LENGTH,
        PIXEL_PROTOCOL="moevie-rgb-bicubic-short448-v2",
        SAYSEE_ROOT=ROOT, load_visual=load_visual, load_text=load_text,
        encode_texts=encode_texts, sha256_file=sha256_file,
    )
    base.spec = shim
    base.encode_crops = encode_crops
    base.setup = install
    return base


def main(argv=None) -> int:
    base = install()
    return base.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
