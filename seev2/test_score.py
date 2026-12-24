"""Offline regression tests for the portable Say + Format models."""

import gzip
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from .score import score
from src.saysee.conditions import FIG3_FORMAT_CONDITIONS

here = Path(__file__).resolve().parent


class PortableModelTest(unittest.TestCase):
    def test_weights_and_manifest(self):
        r = here.parent / "work/r16"
        j = json.loads((here / "audit.json").read_bytes())
        for name, key in [
            ("eight", "published_grid_sha256"),
            ("precache16", "published_precache_sha256"),
        ]:
            with gzip.open(r / (name + ".jsonl.gz")) as f:
                self.assertEqual(hashlib.file_digest(f, "sha256").hexdigest(), j[key])
        for model, d in j["backbones"].items():
            for file, key in [
                (r / (model + "-eight.pt"), "format_sha256"),
                (here.parent / "results" / model / "say.pt", "say_sha256"),
            ]:
                self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), d[key])
            with np.load(here / (model + ".npz"), allow_pickle=False) as p:
                self.assertEqual(str(p["manifest"]), j["grid_sha256"])
                self.assertEqual(
                    p["conditions"].tolist(), sorted(FIG3_FORMAT_CONDITIONS)
                )
                self.assertEqual(str(p["z_sha256"]), d["features_sha256"])
                self.assertEqual(p["a"].shape, (133, 1280 if model == "pe" else 1024))
                np.testing.assert_allclose(
                    score(p["example_z"], p), p["example_scores"], rtol=0, atol=1e-10
                )
                for bad in [
                    np.zeros_like(p["example_z"]),
                    p["example_z"][:, :-1],
                    np.full_like(p["example_z"], np.nan),
                ]:
                    with self.assertRaises(ValueError):
                        score(bad, p)

    def test_signed_offset(self):
        p = dict(
            w=np.array([1.0, 0.0]),
            a=np.eye(2),
            temperature=0.08,
            intercept=np.zeros(2),
            off=np.array([-1.0, 2.0]),
        )
        q = 1 / (1 + np.exp(-0.08))
        np.testing.assert_allclose(
            score([[1.0, 0.0]], p), [[1.0, 2 - 3 * q, 3 * q - 1]]
        )


if __name__ == "__main__":
    unittest.main()
