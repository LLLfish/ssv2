"""Offline checks for Content A and the path-free reference indexes."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import unittest

from .content import TOPICS, references

ROOT = Path(__file__).resolve().parents[1]


class ContentTest(unittest.TestCase):
    def test_annotation_coverage(self):
        base = ROOT / "work/content"
        report = json.loads((base / "summary.json").read_bytes())
        data = gzip.decompress((base / "qwen_content.jsonl.gz").read_bytes())
        self.assertEqual(hashlib.sha256(data).hexdigest(), report["jsonl_sha256"])
        self.assertFalse(report["accepted"])
        refs = references()
        rows = list(map(json.loads, data.splitlines()))
        self.assertEqual(len(rows), 9424)
        self.assertEqual(len({x["sha256"] for x in rows}), len(rows))
        self.assertEqual({r["primary"] for r in rows}, set(TOPICS))
        for x in rows:
            self.assertEqual(
                set(x),
                {
                    "sha256",
                    "pool",
                    "codec",
                    "primary",
                    "secondary",
                    "ambiguous",
                    "dark_fraction",
                    "needs_review",
                    "role",
                    "plan_index",
                },
            )
            self.assertEqual(x["pool"], refs[x["sha256"]]["pool"])
            self.assertIn(x["secondary"], (*TOPICS, None))
            self.assertEqual(
                x["needs_review"],
                bool(x["ambiguous"] or x["secondary"] or x["dark_fraction"] >= 0.8),
            )
            self.assertIn(
                x["role"],
                [None, "fit"] if x["pool"] == "fit" else [None, "tune", "eval"],
            )
            self.assertEqual(x["role"] is None, x["plan_index"] is None)
        plan = [x for x in rows if x["role"]]
        self.assertEqual(sorted(x["plan_index"] for x in plan), list(range(6614)))
        self.assertEqual(sum(x["needs_review"] for x in rows), 5400)
        self.assertEqual(sum(x["needs_review"] for x in plan), 3493)
        self.assertEqual(
            sum(bool(refs[x["sha256"]]["precache_index"]) for x in plan), 5903
        )
        self.assertEqual(
            sum(
                x["pool"] == "val" and refs[x["sha256"]]["selected_val"] == "0"
                for x in plan
            ),
            20,
        )
        for role, n in [("fit", 2371), ("tune", 468), ("eval", 468)]:
            counts = Counter(x["codec"] for x in plan if x["role"] == role)
            self.assertEqual(counts, {"PNG": n, "JPEG": n})

    def test_index_alignment(self):
        refs = references()
        self.assertEqual(len(refs), 13772)
        for file, count, field in [
            ("eight", 38703, "full_index"),
            ("precache16", 11620, "precache_index"),
        ]:
            with gzip.open(
                ROOT / f"work/r16/{file}.jsonl.gz", "rt", encoding="utf8"
            ) as f:
                rows = list(map(json.loads, f))
            self.assertEqual(len(rows), count)
            for i, x in enumerate(rows):
                ref = refs[x["sha256"]]
                self.assertNotIn("remote_path", ref)
                self.assertNotIn("path", x)
                self.assertEqual(x["ref_id"], ref["ref_id"])
                self.assertEqual(i, x[field] if field in x else int(ref[field]))
        report = json.loads((ROOT / "work/complete/audit16/report.json").read_bytes())
        self.assertEqual(len(report["scene_candidates"]), 79)
        for pair in report["scene_candidates"]:
            self.assertEqual(len(set(pair["sha256"])), 2)
            for h in pair["sha256"]:
                self.assertEqual(refs[h]["source"], pair["source"])
