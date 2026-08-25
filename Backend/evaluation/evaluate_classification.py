"""Evaluate the DR severity classifier on the held-out APTOS validation split.

Reports overall accuracy, quadratic weighted kappa (the reference metric for
ICDR grading), the confusion matrix, per-grade precision/recall/F1 and the
clinically relevant referable-DR operating point (grade >= 2).

Usage::

    python -m Backend.evaluation.evaluate_classification \\
        --model Backend/models_research/dr_classifier/dr_classifier.keras \\
        --report-json reports/aptos_validation.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import tensorflow as tf

from Backend.datasets.aptos import GRADES, AptosDataset, AptosSample
from Backend.evaluation.metrics import (
    accuracy,
    binary_rates,
    confusion_matrix,
    format_confusion_matrix,
    per_class_scores,
    quadratic_weighted_kappa,
    roc_auc,
)
from Backend.training.train_dr_classifier import IMG_SIZE, make_dataset

REFERABLE_THRESHOLD = 2


def predict(
    model: tf.keras.Model, samples: Sequence[AptosSample], batch_size: int
) -> np.ndarray:
    """Return the (n_samples, n_classes) softmax matrix produced by ``model``."""
    dataset = make_dataset(samples, IMG_SIZE, batch_size, training=False)
    return np.asarray(model.predict(dataset, verbose=0))


def evaluate(probabilities: np.ndarray, y_true: Sequence[int]) -> Dict[str, object]:
    """Return every classification metric derived from ``probabilities``."""
    num_classes = probabilities.shape[1]
    y_pred = probabilities.argmax(axis=1).tolist()
    matrix = confusion_matrix(y_true, y_pred, num_classes)
    scores = per_class_scores(matrix)

    referable_true = [int(grade >= REFERABLE_THRESHOLD) for grade in y_true]
    referable_score = probabilities[:, REFERABLE_THRESHOLD:].sum(axis=1)
    referable_pred = [int(score >= 0.5) for score in referable_score]

    return {
        "num_samples": int(len(y_true)),
        "accuracy": accuracy(matrix),
        "quadratic_weighted_kappa": quadratic_weighted_kappa(y_true, y_pred, num_classes),
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            str(index): {
                "name": GRADES.get(index, str(index)),
                "precision": float(scores["precision"][index]),
                "recall": float(scores["recall"][index]),
                "f1": float(scores["f1"][index]),
                "support": int(scores["support"][index]),
            }
            for index in range(num_classes)
        },
        "referable_dr": {
            **binary_rates(referable_true, referable_pred),
            "auc": roc_auc(referable_true, referable_score),
        },
    }


def format_report(results: Dict[str, object]) -> str:
    """Return ``results`` as a readable text report."""
    per_class: Dict[str, Dict[str, object]] = results["per_class"]  # type: ignore[assignment]
    labels: List[str] = [str(index) for index in sorted(per_class, key=int)]
    matrix = np.asarray(results["confusion_matrix"])

    lines = [
        "DR classification report",
        "=" * 24,
        f"samples : {results['num_samples']}",
        f"accuracy: {results['accuracy']:.4f}",
        f"QWK     : {results['quadratic_weighted_kappa']:.4f}",
        "",
        "Confusion matrix (rows = truth):",
        format_confusion_matrix(matrix, labels),
        "",
        f"{'grade':<20}{'prec':>8}{'recall':>8}{'f1':>8}{'n':>8}",
    ]
    for key in labels:
        entry = per_class[key]
        lines.append(
            f"{key + ' ' + str(entry['name']):<20}"
            f"{float(entry['precision']):>8.3f}"
            f"{float(entry['recall']):>8.3f}"
            f"{float(entry['f1']):>8.3f}"
            f"{int(entry['support']):>8}"
        )

    referable: Dict[str, float] = results["referable_dr"]  # type: ignore[assignment]
    lines += [
        "",
        f"Referable DR (grade >= {REFERABLE_THRESHOLD}):",
        f"  sensitivity: {referable['sensitivity']:.4f}",
        f"  specificity: {referable['specificity']:.4f}",
        f"  AUC        : {referable['auc']:.4f}",
    ]
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the APTOS DR classifier.")
    parser.add_argument("--model", type=Path, required=True, help="Path to the .keras model")
    parser.add_argument("--root", default=None, help="Override data/aptos/")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--split",
        default="validation",
        choices=("validation", "train", "all"),
        help="Which part of APTOS to score.",
    )
    parser.add_argument("--report-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    dataset = AptosDataset(root=args.root)
    train_samples, val_samples = dataset.split(args.validation_fraction, args.seed)
    samples = {"validation": val_samples, "train": train_samples, "all": list(dataset)}[args.split]
    if not samples:
        print(f"No samples in the '{args.split}' split.")
        return 1

    model = tf.keras.models.load_model(args.model)
    probabilities = predict(model, samples, args.batch_size)
    results = evaluate(probabilities, [sample.grade for sample in samples])
    results["model"] = str(args.model)
    results["split"] = args.split

    print(format_report(results))
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(results, indent=2))
        print(f"\nWrote {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
