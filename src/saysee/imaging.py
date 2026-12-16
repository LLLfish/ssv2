"""Image decode and format-condition simulation.

All format copies are built from the same decoded RGB original; the resize kernel
and encoder parameters are frozen here and recorded in the artifacts.
"""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .conditions import parse_format

RESAMPLE = Image.LANCZOS
JPEG_SUBSAMPLING = 2      # 4:2:0, frozen
JPEG_OPTIMIZE = False
JPEG_PROGRESSIVE = False
WEBP_METHOD = 4
FORMAT_PROTOCOL = {
    "resample": "PIL.Image.LANCZOS",
    "jpeg": {"subsampling": JPEG_SUBSAMPLING, "optimize": JPEG_OPTIMIZE,
             "progressive": JPEG_PROGRESSIVE},
    "webp_method": WEBP_METHOD,
    "png": {"optimize": False},
    "decode": "same decoded RGB original per condition group",
}


@lru_cache(maxsize=256)
def load_rgb(path: str) -> np.ndarray:
    with Image.open(path) as img:
        if getattr(img, "n_frames", 1) > 1:
            img.seek(0)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_test_rgb(path: str) -> np.ndarray:
    return load_rgb(path)


def _encode_bytes(array: np.ndarray, size: int | None, codec: str) -> bytes:
    img = Image.fromarray(array, mode="RGB")
    w, h = img.size
    if size is not None and size != min(w, h):
        scale = size / min(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = img.resize((new_w, new_h), RESAMPLE)
    buf = io.BytesIO()
    if codec == "png":
        img.save(buf, format="PNG", optimize=False)
    elif codec.startswith("jpeg"):
        quality = int(codec[4:])
        img.save(buf, format="JPEG", quality=quality,
                 subsampling=JPEG_SUBSAMPLING, optimize=JPEG_OPTIMIZE,
                 progressive=JPEG_PROGRESSIVE)
    elif codec == "webp_lossless":
        img.save(buf, format="WEBP", lossless=True, quality=100, method=WEBP_METHOD)
    elif codec.startswith("webp"):
        img.save(buf, format="WEBP", quality=int(codec[4:]), method=WEBP_METHOD)
    elif codec.startswith("avif"):
        img.save(buf, format="AVIF", quality=int(codec[4:]))
    else:
        raise ValueError(f"unknown codec {codec}")
    return buf.getvalue()


def apply_format(array: np.ndarray, condition: str) -> Image.Image:
    size, codec = parse_format(condition)
    data = _encode_bytes(array, size, codec)
    with Image.open(io.BytesIO(data)) as img:
        return img.convert("RGB")
