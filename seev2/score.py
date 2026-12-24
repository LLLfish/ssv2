"""Score five-crop mean features, or replay the full paired Format holdout from the archive."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def score(z, params):
    z = np.asarray(z, dtype=np.float64)
    w = params["w"]
    if (
        z.ndim != 2
        or len(z) == 0
        or z.shape[1] != len(w)
        or not np.isfinite(z).all()
        or (np.linalg.norm(z, axis=1) == 0).any()
    ):
        raise ValueError(
            f"Expected a finite N x {len(w)} matrix of nonzero five-crop features"
        )
    logits = float(params["temperature"]) * (
        z @ params["a"].astype(float).T + params["intercept"].astype(float)
    )
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    raw = z @ w
    offset = p @ params["off"].astype(float)
    return np.column_stack((raw, offset, raw - offset))


def replay(model, params, archive):
    with zipfile.ZipFile(archive) as pack:
        prefix = "code/saysee-v2/work/r16/"
        manifest = pack.read(prefix + "eight.jsonl")
        if hashlib.sha256(manifest).hexdigest() != str(params["manifest"]):
            raise ValueError("manifest mismatch")
        rows = list(map(json.loads, manifest.splitlines()))
        data = pack.read(prefix + model + "-eight.npy")
        if hashlib.sha256(data).hexdigest() != str(params["z_sha256"]):
            raise ValueError("feature digest mismatch")
        z = np.load(io.BytesIO(data), allow_pickle=False)
    hold = [i for i, r in enumerate(rows) if r["split"] == "val"]
    keys = {(rows[i]["ref_id"], rows[i]["condition"]): j for j, i in enumerate(hold)}
    ids = sorted({k[0] for k in keys})
    conditions = params["conditions"].tolist()
    if (
        len(ids) != 80
        or len(conditions) != 133
        or len(keys) != len(hold)
        or len(keys) != 80 * 133
    ):
        raise ValueError("holdout mismatch")
    mat = np.array([[keys[i, c] for c in conditions] for i in ids])
    scores = score(z[hold], params)[:, [0, 2]][mat]
    baseline = conditions.index("1024_png")
    diffs = scores - scores[:, baseline : baseline + 1]
    rms = np.sqrt(np.mean(diffs.mean(axis=0) ** 2, axis=0))
    np.testing.assert_allclose(rms, params["expected_rms"], rtol=0, atol=1e-9)
    print(model, "80 x 133 PASS", "RMS", *[f"{v:.10f}" for v in rms])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["pe", "moe"], required=True)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--features", type=Path)
    group.add_argument("--replay", action="store_true")
    ap.add_argument("--archive", type=Path, default=HERE.parent / "packs/core.zip")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    with np.load(HERE / (args.model + ".npz"), allow_pickle=False) as p:
        if args.replay:
            replay(args.model, p, args.archive)
        else:
            z = (
                np.load(args.features, allow_pickle=False, mmap_mode="r")
                if args.features
                else p["example_z"]
            )
            if z.ndim != 2 or not len(z):
                ap.error("Features must be a nonempty two-dimensional .npy matrix")
            result = np.vstack(
                [score(z[i : i + 2048], p) for i in range(0, len(z), 2048)]
            )
            if not args.features:
                np.testing.assert_allclose(
                    result, p["example_scores"], atol=1e-10, rtol=0
                )
            if args.out:
                with args.out.open("x", encoding="utf8") as f:
                    np.savetxt(
                        f,
                        result,
                        delimiter=",",
                        header="say,format_offset,say_format",
                        comments="",
                    )
            else:
                print("say,format_offset,say_format")
                for row in result:
                    print(",".join(f"{x:.12g}" for x in row))
