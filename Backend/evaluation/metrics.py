"""Framework-free metric helpers shared by the evaluation scripts."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> np.ndarray:
    """Return the ``num_classes`` x ``num_classes`` matrix with rows = truth."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred, strict=True):
        matrix[int(truth), int(prediction)] += 1
    return matrix


def accuracy(matrix: np.ndarray) -> float:
    """Return the overall accuracy encoded in a confusion ``matrix``."""
    total = matrix.sum()
    return float(np.trace(matrix) / total) if total else 0.0


def per_class_scores(matrix: np.ndarray) -> Dict[str, np.ndarray]:
    """Return per-class precision, recall and F1 derived from ``matrix``."""
    true_positive = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    actual = matrix.sum(axis=1).astype(np.float64)
    precision = np.divide(true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0)
    recall = np.divide(true_positive, actual, out=np.zeros_like(true_positive), where=actual > 0)
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall, denominator, out=np.zeros_like(precision), where=denominator > 0
    )
    return {"precision": precision, "recall": recall, "f1": f1, "support": actual}


def quadratic_weighted_kappa(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> float:
    """Return Cohen's kappa with quadratic weights, the standard DR grading metric."""
    observed = confusion_matrix(y_true, y_pred, num_classes).astype(np.float64)
    total = observed.sum()
    if total == 0:
        return 0.0

    grid = np.arange(num_classes)
    weights = (grid[:, None] - grid[None, :]) ** 2 / (num_classes - 1) ** 2
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total

    denominator = float((weights * expected).sum())
    if denominator == 0:
        return 0.0
    return float(1.0 - (weights * observed).sum() / denominator)


def binary_rates(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Return sensitivity, specificity and their supporting counts for a binary task."""
    truth = np.asarray(y_true).astype(bool)
    prediction = np.asarray(y_pred).astype(bool)
    true_positive = float(np.sum(truth & prediction))
    true_negative = float(np.sum(~truth & ~prediction))
    false_positive = float(np.sum(~truth & prediction))
    false_negative = float(np.sum(truth & ~prediction))
    return {
        "sensitivity": true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0,
        "specificity": true_negative / (true_negative + false_positive)
        if true_negative + false_positive
        else 0.0,
        "tp": true_positive,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
    }


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Return the ROC AUC via the rank (Mann-Whitney U) formulation."""
    truth = np.asarray(y_true).astype(bool)
    values = np.asarray(scores, dtype=np.float64)
    positives = int(truth.sum())
    negatives = int((~truth).sum())
    if positives == 0 or negatives == 0:
        return float("nan")

    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.float64)

    # average ranks within ties so tied scores do not bias the statistic
    sorted_values = values[order]
    start = 0
    while start < len(sorted_values):
        end = start
        while end + 1 < len(sorted_values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        if end > start:
            ranks[order[start : end + 1]] = np.mean(ranks[order[start : end + 1]])
        start = end + 1

    positive_rank_sum = ranks[truth].sum()
    return float((positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def dice_score(truth: np.ndarray, prediction: np.ndarray, smooth: float = 1e-7) -> float:
    """Return the Dice overlap between two binary masks."""
    truth = truth.astype(bool)
    prediction = prediction.astype(bool)
    intersection = float(np.logical_and(truth, prediction).sum())
    return float((2 * intersection + smooth) / (truth.sum() + prediction.sum() + smooth))


def iou_score(truth: np.ndarray, prediction: np.ndarray, smooth: float = 1e-7) -> float:
    """Return the intersection over union between two binary masks."""
    truth = truth.astype(bool)
    prediction = prediction.astype(bool)
    intersection = float(np.logical_and(truth, prediction).sum())
    union = float(np.logical_or(truth, prediction).sum())
    return float((intersection + smooth) / (union + smooth))


def format_confusion_matrix(matrix: np.ndarray, labels: Sequence[str]) -> str:
    """Return ``matrix`` as an aligned text table."""
    width = max(8, max(len(label) for label in labels) + 1)
    header = " " * width + "".join(f"{label:>{width}}" for label in labels)
    rows = [
        f"{labels[index]:<{width}}" + "".join(f"{value:>{width}}" for value in row)
        for index, row in enumerate(matrix)
    ]
    return "\n".join([header, *rows])
