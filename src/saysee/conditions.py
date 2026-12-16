"""Condition families for See: format, image type, content.

Format grid is the pre-registered local reconstruction of plan section 3:
7 short sides x 19 codecs/qualities = 133 conditions. The reference condition
c0 is 1024_png (short side 1024, lossless PNG).
"""
from __future__ import annotations

FORMAT_SIZES = [448, 512, 640, 768, 896, 1024, 1536]
FORMAT_CODECS = (
    ["png"]
    + [f"jpeg{q}" for q in (45, 60, 75, 85, 92, 98)]
    + [f"webp{q}" for q in (45, 60, 70, 80, 90, 95)]
    + ["webp_lossless"]
    + [f"avif{q}" for q in (40, 55, 70, 80, 90)]
)
FORMAT_CONDITIONS = [f"{size}_{codec}" for size in FORMAT_SIZES for codec in FORMAT_CODECS]
FORMAT_REFERENCE = "1024_png"

FIG3_FORMAT_SIZES = [448, 512, 614, 768, 1024, 1536, "native"]
FIG3_FORMAT_CODECS = (
    ["png"]
    + [f"jpeg{q}" for q in (50, 60, 70, 73, 75, 80, 85, 90, 92, 94, 95, 96, 98, 100)]
    + [f"webp{q}" for q in (50, 75, 80, 90)]
)
FIG3_FORMAT_CONDITIONS = [
    f"{size}_{codec}" for size in FIG3_FORMAT_SIZES for codec in FIG3_FORMAT_CODECS
]


def parse_format(condition: str) -> tuple[int | None, str]:
    size_text, codec = condition.split("_", 1)
    return (None if size_text == "native" else int(size_text)), codec


IMAGE_TYPE_SYMBOLS = ["photograph", "painting", "illustration", "3d_render",
                      "screenshot", "document_page"]
CONTENT_SYMBOLS = ["accessory", "animal", "appliance", "electronic", "food",
                   "furniture", "kitchen", "outdoor", "person", "sports", "vehicle"]


def validate_format_grid() -> None:
    if len(FORMAT_CONDITIONS) != 133 or len(set(FORMAT_CONDITIONS)) != 133:
        raise ValueError("format grid must contain 133 unique conditions")
    if FORMAT_REFERENCE not in FORMAT_CONDITIONS:
        raise ValueError("reference condition missing from format grid")
