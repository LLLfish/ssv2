"""AUROC / AP / balanced accuracy for SaySee evaluation records."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score


def basic_metrics(labels: list[int], scores: list[float]) -> dict:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)
    out = {"n": int(len(labels)), "real": int((labels == 0).sum()),
           "fake": int((labels == 1).sum())}
    if len(np.unique(labels)) < 2:
        out.update({"auroc": None, "ap": None})
        return out
    out["auroc"] = float(roc_auc_score(labels, scores))
    out["ap"] = float(average_precision_score(labels, scores))
    return out


def group_metrics(records: list[dict], group_key: str = "group") -> dict:
    grouped = defaultdict(lambda: ([], []))
    for record in records:
        key = record.get(group_key, "all")
        grouped[key][0].append(record["label"])
        grouped[key][1].append(record["score"])
    return {key: basic_metrics(*values) for key, values in sorted(grouped.items())}


def balanced_accuracy(labels: list[int], scores: list[float], threshold: float) -> dict:
    pred = (np.asarray(scores) >= threshold).astype(int)
    labels = np.asarray(labels).astype(int)
    return {
        "threshold": threshold,
        "bacc": float(balanced_accuracy_score(labels, pred)),
        "fpr": float(pred[labels == 0].mean()) if (labels == 0).any() else None,
        "tpr": float(pred[labels == 1].mean()) if (labels == 1).any() else None,
    }
