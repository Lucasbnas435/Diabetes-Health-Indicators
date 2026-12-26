"""Metrics, threshold selection and confidence intervals."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ranking_metrics(y, p) -> dict:
    """Threshold-free metrics: discrimination and probability quality."""
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def threshold_metrics(y, p, threshold: float) -> dict:
    h = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, h, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, h)),
        "balanced_accuracy": float(balanced_accuracy_score(y, h)),
        "precision": float(precision_score(y, h, zero_division=0)),
        "recall": float(recall_score(y, h)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y, h)),
        "mcc": float(matthews_corrcoef(y, h)),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def best_f1_threshold(y, p) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def recall_threshold(y, p, target: float) -> float:
    """Highest threshold that still reaches the target recall."""
    _, recall, thresholds = precision_recall_curve(y, p)
    return float(thresholds[np.flatnonzero(recall[:-1] >= target)[-1]])


def bootstrap_ci(y, probabilities: dict, metric, n: int = 300, seed: int = 42) -> dict:
    """Percentile 95% CI per model. Resamples are shared, so differences are paired."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in probabilities}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        for k, p in probabilities.items():
            draws[k].append(metric(y[idx], np.asarray(p)[idx]))
    return {k: np.asarray(v) for k, v in draws.items()}


def interval(draws) -> list[float]:
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]
