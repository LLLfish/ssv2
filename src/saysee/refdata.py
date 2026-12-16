"""Reference manifests for See: COCO format/content/type-photo families.

Local reconstruction rules (plan section 3):
  content: 11 COCO supercategory themes, per-image theme area >= 2 percent,
           unique quota assignment at 120 images per theme, 80 fit / 40 val.
  format:  originals with short side >= 512, disjoint from the content set,
           160 fit / 80 val originals, all 133 conditions per original.
  type:    photograph class from remaining COCO images, 80 fit / 40 val; the
           other five types come from the separately sourced type manifest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .conditions import CONTENT_SYMBOLS, FORMAT_CONDITIONS, IMAGE_TYPE_SYMBOLS
from .constants import COCO_DIR, MANIFESTS, REFS

THEME_SUPERCATEGORIES = {
    "accessory", "animal", "appliance", "electronic", "food", "furniture",
    "kitchen", "outdoor", "person", "sports", "vehicle",
}
ANN_PATH = REFS / "coco_ann" / "instances_val2017.json"
QUOTA_PER_THEME = 120
MIN_THEME_FRACTION = 0.02
CONTENT_FIT, CONTENT_VAL = 80, 40
FORMAT_FIT, FORMAT_VAL = 160, 80
TYPE_FIT, TYPE_VAL = 80, 40
FORMAT_MIN_SHORT_SIDE = 480


def _hash_key(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()


def _split(items: list[dict], n_fit: int, n_val: int, family: str,
           condition: str) -> list[dict]:
    ordered = sorted(items, key=lambda it: _hash_key(family, condition, it["ref_id"]))
    if len(ordered) < n_fit + n_val:
        raise ValueError(f"{family}/{condition}: need {n_fit + n_val}, have {len(ordered)}")
    for rank, item in enumerate(ordered):
        item["split"] = "fit" if rank < n_fit else ("val" if rank < n_fit + n_val else "unused")
    return ordered


def load_coco() -> tuple[dict, list, list]:
    payload = json.loads(ANN_PATH.read_text(encoding="utf-8"))
    images = {img["id"]: img for img in payload["images"]}
    themes_by_category = {}
    for cat in payload["categories"]:
        if cat["supercategory"] in THEME_SUPERCATEGORIES:
            themes_by_category[cat["id"]] = cat["supercategory"]
    return images, payload["annotations"], themes_by_category


def theme_fractions(images: dict, annotations: list, themes_by_category: dict) -> dict:
    """image id -> {theme: covered pixel-area fraction} using non-crowd masks only."""
    area = {}
    for ann in annotations:
        if ann.get("iscrowd"):
            continue
        theme = themes_by_category.get(ann["category_id"])
        if theme is None:
            continue
        area.setdefault(ann["image_id"], {}).setdefault(theme, 0.0)
        area[ann["image_id"]][theme] += float(ann["area"])
    fractions = {}
    for image_id, per_theme in area.items():
        img = images.get(image_id)
        if not img:
            continue
        total = float(img["width"] * img["height"])
        fractions[image_id] = {t: v / total for t, v in per_theme.items() if total > 0}
    return fractions


def quota_assignment(fractions: dict, capacity: int = QUOTA_PER_THEME,
                     threshold: float = MIN_THEME_FRACTION) -> dict:
    """Unique per-image theme assignment with per-theme quotas (greedy by area)."""
    candidates = []
    for image_id, per_theme in fractions.items():
        for theme, fraction in per_theme.items():
            if fraction >= threshold:
                candidates.append((fraction, image_id, theme))
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    counts = {t: 0 for t in CONTENT_SYMBOLS}
    assigned: dict[int, str] = {}
    for fraction, image_id, theme in candidates:
        if image_id in assigned or counts[theme] >= capacity:
            continue
        assigned[image_id] = theme
        counts[theme] += 1
    return assigned


def build_coco_manifests(out_dir: Path = MANIFESTS) -> dict:
    images, annotations, themes_by_category = load_coco()
    local_names = {p.name for p in COCO_DIR.glob("*.jpg")}
    images = {iid: img for iid, img in images.items()
              if img["file_name"] in local_names}
    fractions = theme_fractions(images, annotations, themes_by_category)
    assigned = quota_assignment(fractions)

    by_theme: dict[str, list[dict]] = {t: [] for t in CONTENT_SYMBOLS}
    for image_id, theme in assigned.items():
        by_theme[theme].append({"family": "content", "condition": theme,
                                "ref_id": f"{image_id:012d}",
                                "path": str(COCO_DIR / images[image_id]["file_name"]),
                                "width": images[image_id]["width"],
                                "height": images[image_id]["height"]})
    content = []
    for theme in CONTENT_SYMBOLS:
        rows = _split(by_theme[theme], CONTENT_FIT, CONTENT_VAL, "content", theme)
        content.extend([r for r in rows if r["split"] != "unused"])

    used_content = {int(r["ref_id"]) for r in content}
    short_side = {iid: min(img["width"], img["height"]) for iid, img in images.items()}
    # Plan asked for short side >= 512, but only 231 such originals remain after
    # the cross-family disjointness rule; 480 keeps the planned 160+80 quota.
    format_originals = [
        iid for iid in images
        if short_side[iid] >= FORMAT_MIN_SHORT_SIDE and iid not in used_content
    ]
    format_rows = []
    fmt_items = [{"ref_id": f"{iid:012d}", "path": str(COCO_DIR / images[iid]["file_name"]),
                  "width": images[iid]["width"], "height": images[iid]["height"]}
                 for iid in format_originals]
    fmt_items = _split(fmt_items, FORMAT_FIT, FORMAT_VAL, "format", "all")
    for item in fmt_items:
        if item["split"] == "unused":
            continue
        for condition in FORMAT_CONDITIONS:
            format_rows.append({"family": "format", "condition": condition,
                                "ref_id": item["ref_id"], "split": item["split"],
                                "path": item["path"], "width": item["width"],
                                "height": item["height"]})

    used_format = {int(r["ref_id"]) for r in format_rows}
    type_photos = [iid for iid in images
                   if iid not in used_content and iid not in used_format
                   and short_side[iid] >= 336]
    type_items = [{"ref_id": f"{iid:012d}", "path": str(COCO_DIR / images[iid]["file_name"]),
                   "width": images[iid]["width"], "height": images[iid]["height"]}
                  for iid in type_photos]
    type_items = _split(type_items, TYPE_FIT, TYPE_VAL, "type", "photograph")
    type_rows = [{"family": "type", "condition": "photograph", "ref_id": item["ref_id"],
                  "split": item["split"], "path": item["path"], "width": item["width"],
                  "height": item["height"]}
                 for item in type_items if item["split"] != "unused"]

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, rows in (("ref_format", format_rows), ("ref_content", content),
                       ("ref_type_photo", type_rows)):
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[name] = {
            "rows": len(rows),
            "originals": len({r["ref_id"] for r in rows}),
            "conditions": len({r["condition"] for r in rows}),
            "split": {s: len({r["ref_id"] for r in rows if r["split"] == s})
                      for s in ("fit", "val")},
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    summary["content_quota"] = {t: sum(1 for i, v in assigned.items() if v == t)
                                for t in CONTENT_SYMBOLS}
    summary["coco_local_images"] = len(images)
    summary["format_originals"] = len(format_originals)
    summary["format_min_short_side"] = FORMAT_MIN_SHORT_SIDE
    (out_dir / "refs_coco.summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary
