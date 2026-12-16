"""See: real-image condition calibration (Gaussian discriminant + offsets).

Per family: prototypes mu_k, one Ledoit-Wolf shrunk within-condition covariance,
linear discriminant a_k = Sigma^-1 mu_k and intercept -0.5 mu_k^T a_k, equal
priors, temperature lambda chosen on the validation split by condition-balanced
negative log likelihood. Offsets are the score shifts along w; format keeps the
sign (paired originals), type and content are clipped at zero.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.covariance import ledoit_wolf

LAMBDA_GRID = np.array([0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.0,
                        1.5, 2.0, 3.0, 4.0, 6.0, 8.0], dtype=np.float64)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def build_family(rows: list[dict], z: np.ndarray, w: np.ndarray, *,
                 family: str, reference: str, clip_offsets: bool, fixed_lambda=None) -> dict:
    conditions = sorted({row["condition"] for row in rows})
    index = {c: i for i, c in enumerate(conditions)}
    cond = np.array([index[row["condition"]] for row in rows])
    split = np.array([row["split"] for row in rows])
    fit = split == "fit"
    val = split == "val"

    mu = np.stack([z[fit & (cond == k)].mean(axis=0) for k in range(len(conditions))])
    residuals = z[fit] - mu[cond[fit]]
    cov, shrinkage = ledoit_wolf(residuals, assume_centered=False)
    sigma = np.asarray(cov, dtype=np.float64)
    mu64 = mu.astype(np.float64)
    a = np.linalg.solve(sigma, mu64.T).T          # (K,1024)
    intercept = -0.5 * np.einsum("kd,kd->k", mu64, a)

    def nll(lam: float) -> float:
        logits = lam * (z[val] @ a.T + intercept)
        probs = _softmax(logits)
        true = cond[val]
        losses = -np.log(np.clip(probs[np.arange(len(true)), true], 1e-12, None))
        per_condition = [losses[true == k].mean() for k in range(len(conditions))
                         if (true == k).any()]
        return float(np.mean(per_condition))

    if fixed_lambda is not None:
        lam, best = float(fixed_lambda), None
    else:
        if not val.any():
            raise ValueError("Temperature tuning requires validation data")
        lam = float(min(LAMBDA_GRID, key=nll))
        best = nll(lam)

    fit_score = z[fit] @ w
    if family == "format":
        original = np.array([row["ref_id"] for row in rows])[fit]
        scores = {}
        for ref_id in np.unique(original):
            mask = original == ref_id
            scores[ref_id] = {int(k): float(fit_score[mask & (cond[fit] == k)][0])
                              for k in np.unique(cond[fit][mask])}
        ref_k = index[reference]
        off = np.zeros(len(conditions))
        for k in range(len(conditions)):
            deltas = [scores[ref][k] - scores[ref][ref_k] for ref in scores
                      if k in scores[ref] and ref_k in scores[ref]]
            off[k] = float(np.mean(deltas)) if deltas else 0.0
        off[ref_k] = 0.0
        offset_mode = "paired_within_original_signed"
    else:
        means = np.array([fit_score[cond[fit] == k].mean() for k in range(len(conditions))])
        if reference == "__global__":
            base = float(fit_score.mean())
        else:
            base = float(means[index[reference]])
        off = means - base
        if reference in index:
            off[index[reference]] = 0.0
        if clip_offsets:
            off = np.maximum(off, 0.0)
        offset_mode = "class_mean_minus_reference_clip0"

    diagnostics = {
        "conditions": len(conditions),
        "fit_rows": int(fit.sum()),
        "val_rows": int(val.sum()),
        "lambda": lam,
        "val_nll": best,
        "shrinkage": float(shrinkage),
        "offset_abs_max": float(np.abs(off).max()),
        "offset_positive_max": float(off.max()),
    }
    return {
        "family": family,
        "reference": reference,
        "conditions": conditions,
        "mu": mu.astype(np.float32),
        "a": a.astype(np.float32),
        "intercept": intercept.astype(np.float32),
        "lambda": lam,
        "off": off.astype(np.float32),
        "offset_mode": offset_mode,
        "diagnostics": diagnostics,
    }


def correction(family: dict, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (posterior (N,K), expected offset b_f (N,))."""
    a = family["a"].astype(np.float64)
    intercept = family["intercept"].astype(np.float64)
    logits = family["lambda"] * (z @ a.T + intercept)
    probs = _softmax(logits)
    return probs, probs @ family["off"].astype(np.float64)
