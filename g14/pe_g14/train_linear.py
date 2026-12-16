"""PE-Core-G/14-448 linear-probe training entry (DDA dataset, unchanged config).

The G14 backbone is injected into the existing, validated training loop through
pe_g14.spec.BACKEND, so optimizer, schedule, loss, logging, checkpoint cadence
and resume semantics stay identical to the PE-Core-L14-336 protocol. Only the
model identity (weights, 448 input, 1280-d feature) changes.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import torch

from . import spec

ROOT = spec.SAYSEE_ROOT


def _load_config(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path):
    return spec.sha256_file(path)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)


def _peak_rss_bytes():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        try:
            kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
            return int(counters.PeakWorkingSetSize) if ok else None
        except (AttributeError, OSError):
            return None
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except ImportError:
        return None


def _validate_protocol(config, workers, smoke):
    training = config["training"]
    pe_cfg = config["pe"]
    fixed = {
        "pair_batch_size": 2,
        "accumulation_steps": 4,
        "lr": 1e-4,
        "weight_decay": 0.0,
        "scheduler_t_max": 1000,
        "scheduler_eta_min": 1e-7,
        "seed": 42,
        "drop_last": True,
        "persistent_workers": False,
        "betas": [0.9, 0.999],
        "prefetch_factor": 2,
        "scheduler": "CosineAnnealingLR",
    }
    for key, expected in fixed.items():
        if training.get(key) != expected:
            raise ValueError(f"Configured {key}={training.get(key)!r}; this protocol requires {expected!r}")
    if int(training.get("crop_size", 0)) != spec.IMAGE_SIZE:
        raise ValueError(f"G14 training requires crop_size={spec.IMAGE_SIZE}")
    if training.get("precision") != "bf16_encoder_autocast_fp32_head_loss":
        raise ValueError("This protocol requires BF16 encoder autocast and an FP32 head/loss")
    if training.get("loss") != "0.5*BCEWithLogitsLoss":
        raise ValueError("This protocol requires 0.5*BCEWithLogitsLoss")
    if training.get("checkpoint_every_updates", 250) != 250 or training.get("checkpoint_every_seconds", 300) != 300:
        raise ValueError("This restartable protocol requires checkpoint intervals of 250 updates or 300 seconds")
    if not smoke and int(training.get("epochs", 0)) != 1:
        raise ValueError("The configured formal run is exactly one epoch")
    if not smoke and workers != 2:
        raise ValueError("Worker overrides are diagnostic only; formal training requires workers=2")
    if pe_cfg.get("model_name", spec.MODEL_NAME) != spec.MODEL_NAME:
        raise ValueError("pe.model_name must be PE-Core-G14-448")
    if int(pe_cfg.get("output_dim", 0)) != spec.FEATURE_DIM:
        raise ValueError(f"pe.output_dim must be {spec.FEATURE_DIM}")
    if str(pe_cfg.get("weights_sha256", "")).lower() != spec.WEIGHTS_SHA256:
        raise ValueError("pe.weights_sha256 must pin the supported PE-Core-G14-448 checkpoint")
    if pe_cfg.get("code_commit") != spec.CODE_REVISION:
        raise ValueError("pe.code_commit must pin the PE vendor revision")
    if int(training.get("workers", -1)) != 2:
        raise ValueError("Formal config requires workers=2")


def main(argv=None):
    spec.ensure_dda_path()
    from training.pe import checkpointing

    return checkpointing.run_training(
        argv,
        root=spec.DDA_ROOT,
        load_config=_load_config,
        validate_protocol=_validate_protocol,
        sha256_file=_sha256,
        seed_all=_seed,
        peak_rss_bytes=_peak_rss_bytes,
        pe_backend=spec.BACKEND,
    )


if __name__ == "__main__":
    raise SystemExit(main())
