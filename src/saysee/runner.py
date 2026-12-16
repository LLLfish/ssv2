"""Resumable feature extraction: writes a float32 memmap plus a state file.

Checkpointing contract:
  <name>.z.npy   float32 (N,1024) memory map, one row per frozen item index
  <name>.state.json  {"completed": int, "failures": [...], "seconds": float, ...}
  <name>.meta.json   protocol, counts, hashes, throughput samples
A restart resumes at state["completed"] because the item order is frozen.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .dataset import CropDataset
from .pe_backbone import encode_crops, load_visual

try:  # optional host-memory telemetry
    import psutil
except Exception:  # pragma: no cover
    psutil = None


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def rss_gb() -> float:
    if psutil is None:
        return 0.0
    return psutil.Process().memory_info().rss / 1e9


def extract(items: list[dict], out_dir: Path, name: str, *, batch_size: int = 8,
            workers: int = 2, device: str = "cuda", verify_hash: bool = True,
            flush_batches: int = 20, log_every: int = 10) -> dict:
    n = len(items)
    out_dir.mkdir(parents=True, exist_ok=True)
    z_path = out_dir / f"{name}.z.npy"
    state_path = out_dir / f"{name}.state.json"
    meta_path = out_dir / f"{name}.meta.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {"completed": 0, "failures": [], "seconds": 0.0, "batches": 0}
    if z_path.exists():
        z = np.load(z_path, mmap_mode="r+")
        if z.shape != (n, 1024):
            raise ValueError(f"existing memmap shape {z.shape} != {(n, 1024)}")
    else:
        z = np.lib.format.open_memmap(z_path, mode="w+", dtype=np.float32, shape=(n, 1024))

    if state["completed"] >= n:
        return {"name": name, "completed": n, "failures": state["failures"],
                "skipped": True, "z_path": str(z_path)}

    encoder, pe_meta = load_visual(device=device, verify_hash=verify_hash)
    torch.cuda.reset_peak_memory_stats() if device.startswith("cuda") else None
    dataset = CropDataset(items)
    indices = list(range(state["completed"], n))
    loader = DataLoader(
        Subset(dataset, indices), batch_size=batch_size, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None, drop_last=False,
    )
    done = state["completed"]
    failures = list(state["failures"])
    start = time.time() - float(state.get("seconds", 0.0))
    last_log = start
    last_flush = time.time()
    batches = int(state.get("batches", 0))
    samples = []
    for step, (idxs, crops, ok) in enumerate(loader):
        idx_list = idxs.tolist()
        ok_list = [bool(v) for v in ok.tolist()]
        good = [i for i, flag in zip(idx_list, ok_list) if flag]
        if good:
            pos = [j for j, flag in enumerate(ok_list) if flag]
            with torch.no_grad():
                feats = encode_crops(encoder, crops[pos], device=device)
            feats = feats.cpu().numpy()
            for row, idx in enumerate(good):
                z[idx] = feats[row]
        failures.extend([i for i, flag in zip(idx_list, ok_list) if not flag])
        done = max(idx_list) + 1
        batches += 1
        now = time.time()
        if step % flush_batches == 0:
            z.flush()
            _atomic_json(state_path, {"completed": done, "failures": failures,
                                      "seconds": now - start, "batches": batches})
            last_flush = now
        if step % log_every == 0:
            elapsed = now - last_log
            speed = (len(idx_list) * log_every) / max(elapsed, 1e-6) if step else 0.0
            gpu = torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else 0.0
            samples.append({"step": step, "images": done, "img_per_s": round(speed, 2),
                            "gpu_peak_gb": round(gpu, 2), "rss_gb": round(rss_gb(), 2)})
            print(f"[{name}] {done}/{n} imgs  {speed:.1f} img/s  gpu_peak={gpu:.2f}GB "
                  f"rss={rss_gb():.2f}GB", flush=True)
            last_log = now
    z.flush()
    elapsed = time.time() - start
    _atomic_json(state_path, {"completed": done, "failures": failures,
                              "seconds": elapsed, "batches": batches})
    _atomic_json(meta_path, {
        "name": name, "items": n, "batch_size": batch_size, "workers": workers,
        "device": device, "pe": pe_meta, "elapsed_seconds": round(elapsed, 2),
        "img_per_s": round(n / max(elapsed, 1e-6), 2),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.startswith("cuda") else 0.0,
        "host_rss_gb": round(rss_gb(), 2),
        "samples": samples[-40:],
        "failures": failures[:500],
        "failure_count": len(failures),
    })
    return {"name": name, "completed": done, "failures": failures,
            "seconds": round(elapsed, 2), "img_per_s": round(n / max(elapsed, 1e-6), 2),
            "z_path": str(z_path)}
