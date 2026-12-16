"""Torch dataset over a frozen item list with the SaySee 5-crop contract."""
from __future__ import annotations

import torch
from PIL import Image
from torch.utils.data import Dataset

from .imaging import apply_format, load_rgb
from .pe_backbone import image_to_crops


class CropDataset(Dataset):
    """Items carry at least path; format items also carry a condition string.

    A decode or encode failure yields a zero tensor plus an ok flag instead of
    raising, so one bad file cannot kill a multi-thousand-image run.
    """

    def __init__(self, items: list[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        try:
            array = load_rgb(item["path"])
            if item.get("format_condition"):
                img = apply_format(array, item["format_condition"])
                crops = image_to_crops(img)
            else:
                crops = image_to_crops(Image.fromarray(array))
            return index, crops, 1
        except Exception:
            return index, torch.zeros(5, 3, 336, 336), 0
