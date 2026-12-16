"""Assemble reference item lists and merge the sourced image-type manifest."""
from __future__ import annotations

import json
from pathlib import Path

from .constants import MANIFESTS, REFS


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def merge_type_manifest() -> dict:
    """COCO photographs plus the sourced non-photo type references."""
    photo_rows = read_jsonl(MANIFESTS / "ref_type_photo.jsonl")
    sourced = REFS / "type" / "manifest.jsonl"
    rows = list(photo_rows)
    sourced_rows = read_jsonl(sourced) if sourced.exists() else []
    for row in sourced_rows:
        raw_path = row.get("local_path") or row.get("path")
        if raw_path is None:
            raise ValueError(f"sourced type row has no path: {row}")
        path = Path(raw_path)
        if not path.is_absolute():
            path = (REFS / "type" / path).resolve()
        split = row.get("split")
        if split not in ("fit", "val"):
            split = "fit" if "fit" in str(path) else "val"
        rows.append({
            "family": "type",
            "condition": row["type"],
            "ref_id": row.get("ref_id") or path.stem,
            "split": split,
            "path": str(path),
            "width": row.get("width"),
            "height": row.get("height"),
            "source_url": row.get("source_url"),
            "license": row.get("license"),
        })
    write_jsonl(MANIFESTS / "ref_type.jsonl", rows)
    counts = {}
    for row in rows:
        counts.setdefault(row["condition"], {"fit": 0, "val": 0})[row["split"]] += 1
    summary = {"rows": len(rows), "per_condition": counts,
               "sourced_rows": len(sourced_rows),
               "sourced_manifest": str(sourced)}
    (MANIFESTS / "ref_type.summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def extract_items(family: str) -> list[dict]:
    if family == "format":
        rows = read_jsonl(MANIFESTS / "ref_format.jsonl")
        return [{"path": r["path"], "format_condition": r["condition"]} for r in rows]
    if family == "content":
        return [{"path": r["path"]} for r in read_jsonl(MANIFESTS / "ref_content.jsonl")]
    if family == "type":
        return [{"path": r["path"]} for r in read_jsonl(MANIFESTS / "ref_type.jsonl")]
    if family == "format_hires":
        rows = read_jsonl(MANIFESTS / "ref_format_hires.jsonl")
        return [{"path": r["path"], "format_condition": r["condition"]} for r in rows]
    if family == "type_photo_hires":
        return [{"path": r["path"]} for r in read_jsonl(MANIFESTS / "ref_type_photo_hires.jsonl")]
    raise ValueError(family)
