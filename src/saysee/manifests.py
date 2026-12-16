"""Frozen test-set manifests for the first-round SaySee evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .constants import DATASETS, MANIFESTS

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def _walk(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def _rel(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def build_synthbuster() -> list[dict]:
    base = DATASETS["synthbuster"]
    items = []
    for path in _walk(base / "real_RAISE_1k"):
        items.append({"dataset": "synthbuster", "path": str(path), "label": 0,
                      "group": "real", "rel": _rel(path, base)})
    for path in _walk(base / "fake"):
        generator = path.relative_to(base / "fake").parts[1] if len(
            path.relative_to(base / "fake").parts) > 2 else "unknown"
        items.append({"dataset": "synthbuster", "path": str(path), "label": 1,
                      "group": generator, "rel": _rel(path, base)})
    return items


def build_wildrf() -> list[dict]:
    base = DATASETS["wildrf"]
    items = []
    for path in _walk(base):
        parts = path.relative_to(base).parts
        platform = parts[0]
        label = 1 if parts[1].startswith("1_") else 0
        items.append({"dataset": "wildrf", "path": str(path), "label": label,
                      "group": platform, "rel": _rel(path, base)})
    return items


def build_bfree() -> list[dict]:
    base = DATASETS["bfree"]
    items = []
    for path in _walk(base):
        label = 1 if path.relative_to(base).parts[0].upper() == "FAKE" else 0
        items.append({"dataset": "bfree", "path": str(path), "label": label,
                      "group": "bfree", "rel": _rel(path, base)})
    return items


BUILDERS = {"synthbuster": build_synthbuster, "wildrf": build_wildrf,
            "bfree": build_bfree}


def write_manifest(name: str, out_dir: Path = MANIFESTS) -> dict:
    items = BUILDERS[name]()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = {
        "dataset": name,
        "images": len(items),
        "real": sum(1 for i in items if i["label"] == 0),
        "fake": sum(1 for i in items if i["label"] == 1),
        "groups": {g: sum(1 for i in items if i["group"] == g)
                   for g in sorted({i["group"] for i in items})},
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "suffixes": {s: sum(1 for i in items if Path(i["rel"]).suffix.lower() == s)
                     for s in sorted({Path(i["rel"]).suffix.lower() for i in items})},
    }
    (out_dir / f"{name}.summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def load_manifest(name: str, out_dir: Path = MANIFESTS) -> list[dict]:
    path = out_dir / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
