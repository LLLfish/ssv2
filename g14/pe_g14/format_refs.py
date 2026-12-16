"""Build the Fig. 3 format manifest from the frozen high-resolution originals."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.saysee.conditions import FIG3_FORMAT_CONDITIONS, FORMAT_REFERENCE


def build_manifest(source: Path, output: Path) -> None:
    originals = {}
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["family"] != "format":
                raise ValueError("expected only format reference rows")
            selected = originals.get(row["ref_id"])
            if selected and (selected["path"], selected["split"]) != (row["path"], row["split"]):
                raise ValueError(f"inconsistent reference {row['ref_id']}")
            if not selected or row["condition"] == FORMAT_REFERENCE:
                originals[row["ref_id"]] = row
    if not originals or any(row["condition"] != FORMAT_REFERENCE for row in originals.values()):
        raise ValueError("each source original must have the 1024_png reference row")

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in originals.values():
            for condition in FIG3_FORMAT_CONDITIONS:
                updated = {**row, "condition": condition, "format_grid": "paper_fig3"}
                handle.write(json.dumps(updated, ensure_ascii=False) + "\n")
    tmp.replace(output)
    counts = Counter(row["split"] for row in originals.values())
    print(f"{output}: {len(originals)} originals {dict(counts)}, "
          f"{len(originals) * len(FIG3_FORMAT_CONDITIONS)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("use a new output path to preserve the source manifest")
    build_manifest(args.source, args.output)
