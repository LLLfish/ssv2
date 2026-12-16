"""448-pixel input protocol for PE-Core-G/14-448.

Two compatible views are provided:
  * single center crop 448 (training-time view and DDA linear inference),
  * five native 448 crops (SaySee protocol: TL, TR, BL, BR, center).
Short sides below 448 are enlarged using bicubic interpolation.
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CROP = 448
MEAN = 0.5
STD = 0.5


def decode_rgb(path: str) -> np.ndarray:
    with Image.open(path) as img:
        if getattr(img, "n_frames", 1) > 1:
            img.seek(0)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


load_rgb = lru_cache(maxsize=128)(decode_rgb)


def _resize_short(arr: np.ndarray, crop: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if min(h, w) >= crop:
        return arr
    size = (round(w * crop / min(h, w)), round(h * crop / min(h, w)))
    return np.asarray(Image.fromarray(arr).resize(size, Image.Resampling.BICUBIC))


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    ten = torch.from_numpy(np.array(arr, copy=True)).permute(2, 0, 1).float() / 255.0
    return (ten - MEAN) / STD


def five_crop_coords(height: int, width: int, crop: int = CROP) -> list[tuple[int, int]]:
    if height < crop or width < crop:
        raise ValueError("image must be resized to at least one crop before windowing")
    y = [0, 0, height - crop, height - crop, (height - crop) // 2]
    x = [0, width - crop, 0, width - crop, (width - crop) // 2]
    return list(zip(y, x))


def _rgb_array(img) -> np.ndarray:
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return np.ascontiguousarray(arr, dtype=np.uint8)


def image_to_crops(img, crop: int = CROP) -> torch.Tensor:
    arr = _resize_short(_rgb_array(img), crop)
    h, w = arr.shape[:2]
    return torch.stack([_to_tensor(arr[y:y + crop, x:x + crop])
                        for y, x in five_crop_coords(h, w, crop)])


def image_to_center_crop(img, crop: int = CROP) -> torch.Tensor:
    """torchvision CenterCrop semantics: bicubic short-side upscaling then center crop."""
    arr = _resize_short(_rgb_array(img), crop)
    h, w = arr.shape[:2]
    top, left = (h - crop) // 2, (w - crop) // 2
    return _to_tensor(arr)[:, top:top + crop, left:left + crop]


def _autocast(encoder, device):
    """Run a bf16-loaded encoder under bf16 autocast; fp32 encoders need nothing."""
    param = next(encoder.parameters())
    if param.dtype == torch.bfloat16:
        return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def encode_crops(encoder, crops: torch.Tensor, device="cuda") -> torch.Tensor:
    """(N,5,3,448,448) -> (N,1280): per-crop L2 then mean over the five crops."""
    n, k = crops.shape[:2]
    flat = crops.reshape(n * k, *crops.shape[2:]).to(device, non_blocking=True)
    with _autocast(encoder, device):
        feat = encoder(flat)
    feat = F.normalize(feat.float(), dim=-1).reshape(n, k, feat.shape[-1])
    return feat.mean(dim=1)


@torch.no_grad()
def encode_single(encoder, images: torch.Tensor, device="cuda") -> torch.Tensor:
    """(N,3,448,448) -> (N,1280) with the official encoder output (no extra L2)."""
    with _autocast(encoder, device):
        feat = encoder(images.to(device, non_blocking=True))
    return feat.float()
