"""Audit an extracted, trusted See v2 core.zip. Output files are written under --out only."""

import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import numpy as np
import torch
from torch.nn.functional import normalize

if __package__:
    from .score import score
else:
    from score import score


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return list(map(json.loads, p.read_bytes().splitlines()))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def public_url(value):
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username:
        raise ValueError("Expected a public source URL")
    query = "&".join(q for q in parts.query.split("&") if q == "download=1")
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path.replace("@", "%40"), query, "")
    )


def export_index(path, records, fields):
    """Keep original row order but never publish local filenames or arbitrary metadata."""
    sha = hashlib.sha256()
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as f:
        for row in records:
            entry = {key: row[key] for key in fields}
            line = (json.dumps(entry, separators=(",", ":")) + "\n").encode()
            sha.update(line)
            f.write(line)
    return sha.hexdigest()


def direction(s):
    x = normalize(s["text_embeddings"].float(), dim=-1)

    def unit(v):
        return normalize(v, dim=-1)

    def mean(idx):
        return unit(x[idx].mean(0))

    groups = collections.defaultdict(list)
    for pair in s["pairs"]:
        t = pair["type"]
        groups[t].append(
            unit(0.5 * mean(pair["gen"]) + 0.5 * mean(s["generator_index"][t]))
            - mean(pair["real"])
        )
    return (
        torch.stack([torch.stack(v).mean(0) for v in groups.values()])
        .mean(0)
        .double()
        .numpy()
    )


def audit(base, out):
    if not __debug__:
        raise RuntimeError("Run without -O so all integrity checks are active.")
    out.mkdir(exist_ok=True, parents=True)
    r = base / "work/r16"
    manifest = r / "eight.jsonl"
    grid = rows(manifest)
    assert len(grid) == 38703 == len({(x["ref_id"], x["condition"]) for x in grid})
    ids = {s: {x["sha256"] for x in grid if x["split"] == s} for s in ["fit", "val"]}
    assert (
        len(ids["fit"]) == 211
        and len(ids["val"]) == 80
        and ids["fit"].isdisjoint(ids["val"])
    )
    by_id = collections.defaultdict(set)
    for x in grid:
        by_id[x["ref_id"]].add(x["condition"])
    cond = sorted({x["condition"] for x in grid})
    assert (
        len(cond) == 133
        and len(by_id) == 291
        and all(len(v) == 133 for v in by_id.values())
    )
    v = rows(base / "work/complete/audit16/verified.jsonl")
    photos = rows(base / "work/photos2510/photo_candidates.jsonl")
    chosen = {x["sha256"] for x in photos}
    cache = rows(r / "precache16.jsonl")
    prec = {x["sha256"]: i for i, x in enumerate(cache)}
    unique = {x["sha256"] for x in v}
    assert (
        len(v) == len(unique) == 13772
        and len(chosen) == 2510
        and len(prec) == len(cache) == 11620
    )
    assert chosen <= {x["sha256"] for x in v if x["bucket"] == "val"}
    assert ids["fit"] | ids["val"] == {
        x["sha256"] for x in v if x["bucket"] == "format"
    }
    assert all(x["sha256"] in unique for x in cache)
    # A pair of older illustration entries used title aliases instead of page IDs.
    canonical = {x["sha256"]: x for x in v}
    for item in cache:
        ref = canonical[item["sha256"]]
        assert (item["source"], item["pool"]) == (ref["origin"], ref["bucket"])
        item["ref_id"] = ref["ref_id"]
    inv = read(base / "work/complete/inventory.json")
    counts = collections.Counter((x["bucket"], x["origin"]) for x in v)
    for group, src in counts:
        assert counts[group, src] == inv[group][src]["available"]
    report = {
        "grid_sha256": digest(manifest),
        "published_grid_sha256": export_index(
            out / "eight.jsonl.gz",
            grid,
            (
                "full_index",
                "old_index",
                "sha256",
                "ref_id",
                "source",
                "split",
                "family",
                "format_grid",
                "condition",
            ),
        ),
        "published_precache_sha256": export_index(
            out / "precache16.jsonl.gz", cache, ("sha256", "ref_id", "source", "pool")
        ),
        "pools": dict(collections.Counter(x["bucket"] for x in v)),
        "val_codec": dict(collections.Counter(x.get("codec") for x in photos)),
        "selected_val_missing_in_precache": dict(
            collections.Counter(x["source"] for x in photos if x["sha256"] not in prec)
        ),
        "cache": dict(collections.Counter(x["pool"] for x in cache)),
        "scene_candidates": len(
            read(base / "work/complete/audit16/report.json")["scene_candidates"]
        ),
        "missing_license": sum(not x.get("license") for x in v),
        "reviews": {},
        "backbones": {},
    }
    for kind in ["types", "topics"]:
        with (r / (kind + "-review.csv")).open(encoding="utf-8-sig") as f:
            records = list(csv.DictReader(f))
        report["reviews"][kind] = dict(
            rows=len(records),
            **{
                k: sum(bool(x[k].strip()) for x in records)
                for k in ["primary", "accepted"]
            }
        )
    with gzip.GzipFile(
        filename=str(out / "references.csv.gz"), mode="wb", mtime=0
    ) as f, io.TextIOWrapper(f, encoding="utf-8-sig", newline="") as stream:
        wr = csv.writer(stream)
        wr.writerow(
            [
                "pool",
                "source",
                "split",
                "ref_id",
                "sha256",
                "source_url",
                "member",
                "license",
                "width",
                "height",
                "selected_val",
                "precache_index",
            ]
        )
        for x in v:
            url = x.get("source_url") or x.get("url")
            assert url
            wr.writerow(
                [
                    x["bucket"],
                    x["origin"],
                    x.get("split"),
                    x["ref_id"],
                    x["sha256"],
                    public_url(url),
                    x.get("member"),
                    x.get("license"),
                    x["width"],
                    x["height"],
                    int(x["sha256"] in chosen),
                    prec.get(x["sha256"], ""),
                ]
            )
    for m, dim in [("pe", 1280), ("moe", 1024)]:
        res = base / "results" / m
        say = torch.load(res / "say.pt", map_location="cpu", weights_only=True)
        assert digest(res / "say.pt") == read(res / "say.json")["sha256"]
        assert len(say["pairs"]) == 50 and len(say["texts"]) == 422
        pt = r / (m + "-eight.pt")
        with torch.serialization.safe_globals(
            [
                np._core.multiarray._reconstruct,
                np.ndarray,
                np.dtype,
                type(np.dtype("float32")),
                type(np.dtype("float64")),
            ]
        ):
            obj = torch.load(pt, map_location="cpu", weights_only=True)
        fam = obj["format"]
        w = obj["w"]
        assert (
            obj["manifest"] == digest(manifest)
            and fam["conditions"] == cond
            and fam["reference"] == "1024_png"
        )
        assert (
            fam["diagnostics"]["tune_originals"] == 71
            and fam["diagnostics"]["fit_rows"] == 211 * 133
        )
        assert len(fam["tuning_indices"]) == 71 * 133
        assert all(grid[i]["split"] == "fit" for i in fam["tuning_indices"])
        hold = [i for i, x in enumerate(grid) if x["split"] == "val"]
        assert list(fam["holdout_indices"]) == hold
        err = float(np.max(np.abs(direction(say) - w)))
        assert err < 1e-7
        files = {
            "precache16": r / "precache16.jsonl",
            "cross16": r / "cross16.jsonl",
            "history": r / "history.jsonl",
            "format4": base / "work/multisource/format4.jsonl",
            "delta8": r / "delta8.jsonl",
        }
        if m == "moe":
            files["eight"] = manifest
        for k, src in files.items():
            state = read(res / k / (k + ".state.json"))
            z = np.load(res / k / (k + ".z.npy"), mmap_mode="r")
            assert (
                state["manifest_sha256"] == digest(src)
                and not state["failures"]
                and state["completed"] == len(rows(src))
            )
            assert (
                z.shape == (state["completed"], dim)
                and np.isfinite(z).all()
                and (np.linalg.norm(z, axis=1) > 0).all()
            )
        features = r / (m + "-eight.npy")
        z = np.load(features, mmap_mode="r")
        assert (
            z.shape == (38703, dim)
            and np.isfinite(z).all()
            and (np.linalg.norm(z, axis=1) > 0).all()
        )
        if m == "moe":
            assert np.array_equal(z, np.load(res / "eight/eight.z.npy", mmap_mode="r"))
        params = dict(
            w=w,
            a=fam["a"],
            intercept=fam["intercept"],
            off=fam["off"],
            conditions=np.array(cond),
            temperature=fam["lambda"],
            manifest=obj["manifest"],
            z_sha256=digest(features),
            expected_rms=np.array(read(r / (m + "-eight.json"))["raw_rms"]),
        )
        y = score(z[hold], params)
        pairs = {(grid[i]["ref_id"], grid[i]["condition"]): a for i, a in zip(hold, y)}
        refs = sorted({rid for rid, c in pairs})
        shifts = np.array(
            [[pairs[rid, c] - pairs[rid, "1024_png"] for c in cond] for rid in refs]
        )
        rms = np.sqrt(np.mean(shifts.mean(0) ** 2, axis=0))[[0, 2]]
        np.testing.assert_allclose(rms, params["expected_rms"], atol=1e-9, rtol=0)
        np.savez_compressed(
            out / (m + ".npz"), **params, example_z=z[hold[:3]], example_scores=y[:3]
        )
        report["backbones"][m] = dict(
            say_sha256=digest(res / "say.pt"),
            format_sha256=digest(pt),
            features_sha256=digest(features),
            rms=rms.tolist(),
            incremental=bool(obj["incremental"]),
            lambda_multiplier=float(fam["lambda"]),
            max_abs_rebuilt_direction=err,
            max_abs_vs_stored_say_w=float(np.max(np.abs(say["w"].numpy() - w))),
            caches=list(files),
            holdout_rows=len(hold),
        )
    (out / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    audit(args.base, args.out)
