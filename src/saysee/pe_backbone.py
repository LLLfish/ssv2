"""Pinned PE-Core-L14-336 towers plus the SaySee image/text input protocol.

The visual tower follows DDA-Reproduction/training/pe/loader.py (hash + source
revision check, official pooling/projection).  The text tower follows
evaluation/pe_zero_shot.py: instantiate only the text transformer from the same
checkpoint, encode prompts once, then release it.
"""
from __future__ import annotations

import hashlib
import importlib
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .constants import (
    CROP, FEATURE_DIM, NUM_CROPS, PE_CODE_REPO, PE_CODE_REVISION,
    PE_MODEL_NAME, PE_WEIGHTS_PATH, PE_WEIGHTS_SHA256, PE_WEIGHTS_SIZE,
)


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _check_source(source: Path) -> None:
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != PE_CODE_REVISION:
        raise RuntimeError(f"PE source revision mismatch: {revision}")
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if dirty:
        raise RuntimeError("Pinned PE vendor source has tracked modifications")


def _import_pe(repo: Path):
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    pe = importlib.import_module("core.vision_encoder.pe")
    if not Path(pe.__file__).resolve().is_relative_to(repo):
        raise RuntimeError("Imported PE module is outside the pinned checkout")
    transforms = importlib.import_module("core.vision_encoder.transforms")
    return pe, transforms


def verify_checkpoint(verify_hash: bool = True) -> dict:
    if PE_WEIGHTS_PATH.stat().st_size != PE_WEIGHTS_SIZE:
        raise ValueError("PE checkpoint size mismatch")
    _check_source(PE_CODE_REPO)
    digest = sha256_file(PE_WEIGHTS_PATH) if verify_hash else None
    if verify_hash and digest != PE_WEIGHTS_SHA256:
        raise ValueError("PE checkpoint SHA-256 mismatch")
    return {"path": str(PE_WEIGHTS_PATH), "sha256": digest or PE_WEIGHTS_SHA256,
            "size": PE_WEIGHTS_SIZE, "code_revision": PE_CODE_REVISION}


def load_visual(device: str | torch.device = "cuda", verify_hash: bool = True):
    meta = verify_checkpoint(verify_hash=verify_hash)
    pe, _ = _import_pe(PE_CODE_REPO)
    state = torch.load(PE_WEIGHTS_PATH, map_location="cpu", weights_only=True, mmap=True)
    visual_state = {
        key[len("visual."):]: value for key, value in state.items()
        if isinstance(key, str) and key.startswith("visual.")
    }
    if len(visual_state) != 307 or sum(t.numel() for t in visual_state.values()) != 317151232:
        raise ValueError("Unexpected PE-L/14 visual tensor count or dimensions")
    encoder = pe.VisionTransformer.from_config(PE_MODEL_NAME, pretrained=False)
    encoder.load_state_dict(visual_state, strict=True)
    del state, visual_state
    encoder.requires_grad_(False).eval().to(device)
    return encoder, meta


def load_text(device: str | torch.device = "cpu", verify_hash: bool = True):
    meta = verify_checkpoint(verify_hash=verify_hash) if verify_hash else {}
    pe, transforms = _import_pe(PE_CODE_REPO)
    state = torch.load(PE_WEIGHTS_PATH, map_location="cpu", weights_only=True, mmap=True)
    text_state = {k: v for k, v in state.items()
                  if not k.startswith("visual.") and k != "logit_scale"}
    text = pe.TextTransformer(**asdict(pe.PE_TEXT_CONFIG[PE_MODEL_NAME]))
    text.load_state_dict(text_state, strict=True)
    text.requires_grad_(False).eval().to(device)
    tokenizer = transforms.get_text_tokenizer(text.context_length)
    del state, text_state
    return text, tokenizer, meta


@torch.no_grad()
def encode_texts(texts: list[str], text, tokenizer, device="cpu",
                 batch_size: int = 64, norm: bool = True) -> torch.Tensor:
    """Tokenize and encode; reject truncation, return float32 CPU (optionally L2)."""
    context = text.context_length
    lengths = [len(tokenizer.encode(t)) + 2 for t in texts]
    if max(lengths) > context:
        bad = int(np.argmax(lengths))
        raise ValueError(f"prompt {bad} needs {lengths[bad]} tokens > {context}: {texts[bad]!r}")
    out = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        tokens = tokenizer(chunk)
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.to(device)
        emb = text(tokens).float()
        if norm:
            emb = F.normalize(emb, dim=-1)
        out.append(emb.cpu())
    return torch.cat(out, dim=0)


def five_crop_coords(height: int, width: int, crop: int = CROP) -> list[tuple[int, int]]:
    """Deterministic TL, TR, BL, BR, center windows over the padded image."""
    if height < crop or width < crop:
        raise ValueError("image must be padded to at least one crop before windowing")
    y = [0, 0, height - crop, height - crop, (height - crop) // 2]
    x = [0, width - crop, 0, width - crop, (width - crop) // 2]
    return list(zip(y, x))


def image_to_crops(img, crop: int = CROP) -> torch.Tensor:
    """PIL RGB image to (5,3,crop,crop) float32 tensor in PE normalization.

    Short sides below the crop size are symmetrically zero-padded (torchvision
    CenterCrop default fill); images are never upscaled.
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    pad_h = max(0, crop - h)
    pad_w = max(0, crop - w)
    if pad_h or pad_w:
        top, left = pad_h // 2, pad_w // 2
        arr = np.pad(arr, ((top, pad_h - top), (left, pad_w - left), (0, 0)),
                     mode="constant", constant_values=0)
        h, w = arr.shape[:2]
    ten = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0
    ten = (ten - 0.5) / 0.5
    crops = [ten[:, y:y + crop, x:x + crop] for y, x in five_crop_coords(h, w, crop)]
    return torch.stack(crops, dim=0)


@torch.no_grad()
def encode_crops(encoder, crops: torch.Tensor, device="cuda") -> torch.Tensor:
    """(N,5,3,336,336) -> (N,1024) float32: per-crop L2, then mean over crops."""
    n, k = crops.shape[:2]
    flat = crops.reshape(n * k, *crops.shape[2:]).to(device, non_blocking=True)
    feat = encoder(flat).float()
    feat = F.normalize(feat, dim=-1).reshape(n, k, FEATURE_DIM)
    return feat.mean(dim=1)
