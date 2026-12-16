"""Datasets for G14 evaluation and SaySee feature extraction."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.saysee.conditions import FIG3_FORMAT_CONDITIONS, FORMAT_CONDITIONS
from src.saysee.imaging import apply_format

from .imaging import CROP, decode_rgb, image_to_center_crop, image_to_crops, load_rgb

_FORMAT_CONDITIONS = set(FIG3_FORMAT_CONDITIONS) | set(FORMAT_CONDITIONS)
_load_format_rgb = lru_cache(maxsize=1)(decode_rgb)


def format_condition(row: dict) -> str | None:
    condition = row.get("format_condition")
    if row.get("family") == "format":
        declared = row.get("condition", condition)
        if not declared or (condition is not None and condition != declared):
            raise ValueError("format row has a missing or conflicting condition")
        condition = declared
    if condition is not None and condition not in _FORMAT_CONDITIONS:
        raise ValueError(f"unsupported format condition: {condition!r}")
    return condition


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


class ManifestCropDataset(Dataset):
    """Manifest rows -> optional format round trip -> 448 crop tensors.

    five=False returns the center crop (training view); five=True returns the
    five native crops used by SaySee. Decode failures return zeros plus ok=0.
    """

    def __init__(self, rows: list[dict], five: bool = False):
        self.rows = rows
        self.five = five
        self.conditions = [format_condition(row) for row in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        try:
            path = self.rows[index]["path"]
            condition = self.conditions[index]
            image = apply_format(_load_format_rgb(path), condition) if condition else load_rgb(path)
            if self.five:
                return index, image_to_crops(image), 1
            return index, image_to_center_crop(image), 1
        except Exception:
            shape = (5, 3, CROP, CROP) if self.five else (3, CROP, CROP)
            return index, torch.zeros(*shape), 0
