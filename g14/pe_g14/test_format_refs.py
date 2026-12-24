from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.saysee.conditions import FIG3_FORMAT_CONDITIONS, FORMAT_CONDITIONS

from . import saysee_g14
from .data import ManifestCropDataset, read_jsonl
from .format_refs import build_manifest
from .imaging import image_to_crops, load_rgb


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class FormatReferences(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)

    def test_loader_reads_format_condition(self) -> None:
        # Keep codec coverage independent of the server's reference collection.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        photo = Path(folder.name) / "fixture.png"
        pixels = np.random.default_rng(20261224).integers(0, 256, (576, 768, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(photo)
        src = {"path": str(photo), "family": "format"}
        original = {"path": src["path"]}
        conditions = ("native_png", "1024_png", "448_jpeg50", "1024_webp80", "448_jpeg45")
        rows = [original, *[{**src, "condition": condition} for condition in conditions],
                {**src, "path": src["path"] + ".missing", "condition": "1024_png"}]
        index, crops, ok = next(iter(DataLoader(ManifestCropDataset(rows, five=True), batch_size=7)))
        self.assertEqual(index.tolist(), list(range(7)))
        self.assertEqual(ok.tolist(), [1, 1, 1, 1, 1, 1, 0])
        self.assertTrue(torch.equal(crops[0], crops[1]))
        self.assertTrue(torch.equal(crops[0], image_to_crops(load_rgb(src["path"]))))
        for i in range(2, 6):
            self.assertFalse(torch.equal(crops[0], crops[i]))
        self.assertFalse(torch.equal(crops[2], crops[4]))
        self.assertFalse(torch.equal(crops[3], crops[5]))
        self.assertEqual(int(crops[6].count_nonzero()), 0)
        print("actual loader crop hashes", dict(zip(
            ("original", *conditions),
            (hashlib.sha256(crop.numpy().tobytes()).hexdigest()[:16] for crop in crops),
        )))

    def test_manifest_keeps_old_grid_and_creates_paper_grid(self) -> None:
        self.assertEqual(len(set(FIG3_FORMAT_CONDITIONS)), 133)
        self.assertEqual(len(set(FIG3_FORMAT_CONDITIONS) & set(FORMAT_CONDITIONS)), 40)
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "old.jsonl", Path(folder) / "fig3.jsonl"
            original = {"family": "format", "ref_id": "r", "split": "fit", "path": "picture.jpg"}
            old = [{**original, "condition": condition} for condition in FORMAT_CONDITIONS]
            write_rows(source, old)
            build_manifest(source, target)
            self.assertEqual(read_jsonl(source), old)
            actual = read_jsonl(target)
            self.assertEqual([row["condition"] for row in actual], FIG3_FORMAT_CONDITIONS)
            self.assertTrue(all(row["ref_id"] == "r" and row["split"] == "fit" for row in actual))

    def test_fit_rejects_stale_cache_and_omits_failed_pair(self) -> None:
        with tempfile.TemporaryDirectory() as folder, patch.object(saysee_g14.spec, "FEATURE_DIM", 3):
            root = Path(folder)
            manifest, features, state = [root / p for p in ("r.jsonl", "r.z.npy", "r.state.json")]
            source = root / "source.png"
            Image.new("RGB", (448, 448)).save(source)
            rows = [{"family": "format", "split": split, "path": str(source),
                     "ref_id": ref, "condition": cond}
                    for split, ref in (("fit", "a"), ("fit", "b"), ("val", "c"))
                    for cond in ("1024_png", "448_jpeg50")]
            write_rows(manifest, rows)
            np.save(features, np.arange(1, 19, dtype=np.float32).reshape(6, 3))
            saved = {"completed": len(rows), "failures": [0], "pixel_protocol": saysee_g14.spec.PIXEL_PROTOCOL}
            state.write_text(json.dumps(saved), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stale"):
                saysee_g14._reference_data("format", manifest, features, "1024_png")
            saved["format_identity"] = saysee_g14._format_identity(manifest, rows)
            state.write_text(json.dumps(saved), encoding="utf-8")
            retained, z, _, excluded = saysee_g14._reference_data(
                "format", manifest, features, "1024_png")
            self.assertEqual([row["ref_id"] for row in retained], ["b", "b", "c", "c"])
            self.assertEqual(z.shape, (4, 3))
            self.assertEqual(excluded, 2)
            Image.new("RGB", (448, 448), "red").save(source)
            with self.assertRaisesRegex(ValueError, "stale"):
                saysee_g14._reference_data("format", manifest, features, "1024_png")


if __name__ == "__main__":
    unittest.main()
