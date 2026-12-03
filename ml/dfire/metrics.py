"""Classification metrics and latency statistics (numpy only).

A frame is predicted as a threat when ``probability >= threshold``; the Java side uses the
same rule (``BinaryPrediction.label``).
"""

from __future__ import annotations

import math

import numpy as np


def _as_labels(y_true) -> np.ndarray:
    y = np.asarray(y_true)
    if y.ndim != 1:
        raise ValueError("labels must be a 1-D array")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    return y.astype(np.int64)


def confusion(y_true, y_pred) -> dict[str, int]:
    y = _as_labels(y_true)
    p = _as_labels(y_pred)
    if y.shape != p.shape:
        raise ValueError("labels and predictions differ in length")
    return {
        "tp": int(np.sum((y == 1) & (p == 1))),
        "fp": int(np.sum((y == 0) & (p == 1))),
        "tn": int(np.sum((y == 0) & (p == 0))),
        "fn": int(np.sum((y == 1) & (p == 0))),
    }


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else math.nan


def roc_auc(y_true, score) -> float:
    """Area under the ROC curve via the Mann-Whitney statistic; ties get average ranks."""
    y = _as_labels(y_true)
    s = np.asarray(score, dtype=np.float64)
    if s.shape != y.shape:
        raise ValueError("labels and scores differ in length")
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    # Rank of a tie group = mean of the positions it occupies in sorted order (1-based).
    upper = np.cumsum(counts)
    average_rank = upper - (counts - 1) / 2.0
    ranks = average_rank[inverse]
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_metrics(y_true, probability, threshold: float = 0.5) -> dict[str, float]:
    """Accuracy, precision, recall, F1, miss rate, false positive rate and ROC-AUC."""
    y = _as_labels(y_true)
    prob = np.asarray(probability, dtype=np.float64)
    if prob.shape != y.shape:
        raise ValueError("labels and probabilities differ in length")
    c = confusion(y, (prob >= threshold).astype(np.int64))
    precision = _ratio(c["tp"], c["tp"] + c["fp"])
    recall = _ratio(c["tp"], c["tp"] + c["fn"])
    f1 = _ratio(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"])
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "threshold": threshold,
        **c,
        "accuracy": _ratio(c["tp"] + c["tn"], len(y)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "miss_rate": _ratio(c["fn"], c["tp"] + c["fn"]),
        "fpr": _ratio(c["fp"], c["fp"] + c["tn"]),
        "roc_auc": roc_auc(y, prob),
    }


def latency_summary(values_ms) -> dict[str, float]:
    """Mean, std and percentiles (linear interpolation) of latencies in milliseconds."""
    v = np.asarray(values_ms, dtype=np.float64)
    if v.size == 0:
        raise ValueError("no latency values")
    p50, p95, p99 = np.percentile(v, [50, 95, 99])
    return {
        "n": int(v.size),
        "mean_ms": float(v.mean()),
        "std_ms": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "min_ms": float(v.min()),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "max_ms": float(v.max()),
    }
