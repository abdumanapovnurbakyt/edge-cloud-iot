import itertools
import math

import numpy as np
import pytest

from dfire import metrics


def brute_force_auc(y, score):
    pairs = [(p, n) for p, n in itertools.product(range(len(y)), repeat=2) if y[p] == 1 and y[n] == 0]
    wins = sum(1.0 if score[p] > score[n] else 0.5 if score[p] == score[n] else 0.0 for p, n in pairs)
    return wins / len(pairs)


def test_confusion_counts():
    c = metrics.confusion([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert c == {"tp": 2, "fp": 1, "tn": 1, "fn": 1}


def test_binary_metrics_on_known_example():
    y = [1, 1, 1, 0, 0, 0, 0, 1]
    p = [0.9, 0.6, 0.4, 0.2, 0.5, 0.1, 0.3, 0.8]
    m = metrics.binary_metrics(y, p, threshold=0.5)
    # Predictions at 0.5 (p >= 0.5): 1 1 0 0 1 0 0 1 -> tp 3, fn 1, fp 1, tn 3.
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (3, 1, 1, 3)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["precision"] == pytest.approx(3 / 4)
    assert m["recall"] == pytest.approx(3 / 4)
    assert m["f1"] == pytest.approx(3 / 4)
    assert m["miss_rate"] == pytest.approx(1 / 4)
    assert m["fpr"] == pytest.approx(1 / 4)
    assert m["roc_auc"] == pytest.approx(brute_force_auc(y, p))


def test_threshold_is_inclusive():
    assert metrics.binary_metrics([1], [0.5])["tp"] == 1


@pytest.mark.parametrize("seed", range(5))
def test_auc_matches_brute_force_with_ties(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 60)
    score = rng.integers(0, 6, 60) / 5.0
    assert metrics.roc_auc(y, score) == pytest.approx(brute_force_auc(y, score))


def test_auc_extremes():
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert metrics.roc_auc([0, 1], [0.5, 0.5]) == 0.5


def test_auc_is_nan_with_single_class():
    assert math.isnan(metrics.roc_auc([1, 1], [0.2, 0.3]))


def test_labels_must_be_binary():
    with pytest.raises(ValueError, match="0 or 1"):
        metrics.binary_metrics([0, 2], [0.1, 0.2])


def test_latency_summary():
    s = metrics.latency_summary(list(range(1, 101)))
    assert s["n"] == 100
    assert s["mean_ms"] == pytest.approx(50.5)
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05)
    assert s["p99_ms"] == pytest.approx(99.01)
    assert s["max_ms"] == 100
