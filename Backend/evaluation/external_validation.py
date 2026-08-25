"""External validation of the DR classifier on Messidor-2.

Messidor-2 is never used for training, so the gap between its metrics and the
APTOS validation metrics estimates how much performance is lost on images from
unseen cameras and clinics. Optionally compares against an APTOS report written
by ``evaluate_classification`` and flags a significant drop.

Usage::

    python -m Backend.evaluation.external_validation \\
        --model Backend/models_research/dr_classifier/dr_classifier.keras \\
        --baseline-json reports/aptos_validation.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import tensorflow as tf

from Backend.datasets.messidor import MessidorDataset
from Backend.evaluation.evaluate_classification import evaluate, format_report
from Backend.training.train_dr_classifier import IMG_SIZE, decode_image

COMPARED_METRICS: Sequence[str] = ("accuracy", "quadratic_weighted_kappa")


def predict(model: tf.keras.Model, dataset: MessidorDataset, batch_size: int) -> np.ndarray:
    """Return the (n_samples, n_classes) softmax matrix for every Messidor image."""
    paths = [str(path) for path in dataset.image_paths]
    pipeline = (
        tf.data.Dataset.from_tensor_slices(paths)
        .map(lambda path: decode_image(path, IMG_SIZE), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return np.asarray(model.predict(pipeline, verbose=0))


def compare(results: Dict[str, object], baseline: Dict[str, object]) -> Dict[str, float]:
    """Return the external-minus-internal delta for each headline metric."""
    return {
        metric: float(results[metric]) - float(baseline[metric])  # type: ignore[arg-type]
        for metric in COMPARED_METRICS
        if metric in results and metric in baseline
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the DR classifier on Messidor-2.")
    parser.add_argument("--model", type=Path, required=True, help="Path to the .keras model")
    parser.add_argument("--root", default=None, help="Override data/messidor/")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="APTOS report produced by evaluate_classification, used as the reference.",
    )
    parser.add_argument(
        "--max-drop",
        type=float,
        default=0.10,
        help="Exit non-zero when a headline metric drops by more than this amount.",
    )
    parser.add_argument("--report-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    dataset = MessidorDataset(root=args.root)
    if not len(dataset):
        print("Messidor-2 has no gradable images on disk.")
        return 1

    model = tf.keras.models.load_model(args.model)
    probabilities = predict(model, dataset, args.batch_size)
    results = evaluate(probabilities, dataset.labels)
    results["model"] = str(args.model)
    results["dataset"] = "messidor-2"

    print(format_report(results))

    exit_code = 0
    if args.baseline_json:
        baseline = json.loads(args.baseline_json.read_text())
        deltas = compare(results, baseline)
        results["delta_vs_baseline"] = deltas
        print("\nExternal vs internal:")
        for metric, delta in deltas.items():
            print(f"  {metric:<26}{delta:+.4f}")
        if any(delta < -args.max_drop for delta in deltas.values()):
            print(f"\nGeneralisation gap exceeds the allowed {args.max_drop:.2f} drop.")
            exit_code = 1

    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(results, indent=2))
        print(f"\nWrote {args.report_json}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
