"""Evaluate a segmentation model (IDRiD lesions or DRIVE vessels).

Reports per-image and mean Dice / IoU plus pixel-level sensitivity and
specificity at a configurable probability threshold.

Usage::

    python -m Backend.evaluation.evaluate_segmentation \\
        --model Backend/models_research/vessels/vessel_unet.keras --task vessels

    python -m Backend.evaluation.evaluate_segmentation \\
        --model Backend/models_research/lesions/hard_exudates_unet.keras \\
        --task lesions --lesion hard_exudates
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import tensorflow as tf

from Backend.datasets.drive import DriveDataset
from Backend.datasets.idrid import LESION_TYPES, IdridDataset
from Backend.evaluation.metrics import binary_rates, dice_score, iou_score


def load_image(path: Path, image_size: Tuple[int, int]) -> np.ndarray:
    """Return an RGB image resized to ``image_size`` and scaled to [0, 1]."""
    raw = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
    resized = tf.image.resize(raw, image_size)
    return (np.asarray(resized) / 255.0).astype(np.float32)


def load_mask(path: Path | None, image_size: Tuple[int, int]) -> np.ndarray:
    """Return a binary mask resized to ``image_size``; an absent path yields zeros."""
    if path is None:
        return np.zeros(image_size, dtype=bool)
    raw = tf.io.decode_image(tf.io.read_file(str(path)), channels=1, expand_animations=False)
    resized = tf.image.resize(raw, image_size, method="nearest")
    return np.asarray(resized)[..., 0] > 0


def collect_pairs(args: argparse.Namespace) -> List[Tuple[str, Path, Path | None]]:
    """Return (id, image path, ground-truth mask path) triples for the chosen task."""
    if args.task == "vessels":
        dataset = DriveDataset(split=args.split, root=args.root)
        return [
            (sample.image_id, sample.image_path, sample.vessel_path)
            for sample in dataset.annotated
        ]

    lesions = IdridDataset(root=args.root)
    return [
        (sample.image_id, sample.image_path, sample.masks.get(args.lesion))
        for sample in lesions.with_lesion(args.lesion)
    ]


def evaluate_pair(
    model: tf.keras.Model,
    image_path: Path,
    mask_path: Path | None,
    image_size: Tuple[int, int],
    threshold: float,
) -> Dict[str, float]:
    """Return the metrics for a single image / ground-truth mask pair."""
    image = load_image(image_path, image_size)
    truth = load_mask(mask_path, image_size)
    probability = np.asarray(model.predict(image[None, ...], verbose=0))[0, ..., 0]
    prediction = probability >= threshold

    rates = binary_rates(truth.ravel().astype(int), prediction.ravel().astype(int))
    return {
        "dice": dice_score(truth, prediction),
        "iou": iou_score(truth, prediction),
        "sensitivity": rates["sensitivity"],
        "specificity": rates["specificity"],
    }


def summarize(per_image: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Return the mean of every metric across images."""
    if not per_image:
        return {}
    keys = next(iter(per_image.values())).keys()
    return {
        f"mean_{key}": float(np.mean([metrics[key] for metrics in per_image.values()]))
        for key in keys
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a segmentation model.")
    parser.add_argument("--model", type=Path, required=True, help="Path to the .keras model")
    parser.add_argument("--task", choices=("vessels", "lesions"), default="vessels")
    parser.add_argument("--lesion", default="hard_exudates", choices=list(LESION_TYPES))
    parser.add_argument("--split", default="test", choices=("training", "test"))
    parser.add_argument("--root", default=None, help="Override the dataset folder")
    parser.add_argument("--image-size", type=int, nargs=2, default=(512, 512))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--report-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    image_size = (int(args.image_size[0]), int(args.image_size[1]))

    pairs = collect_pairs(args)
    if not pairs:
        print("No annotated images found for this task.")
        return 1

    model = tf.keras.models.load_model(args.model, compile=False)
    per_image = {
        image_id: evaluate_pair(model, image_path, mask_path, image_size, args.threshold)
        for image_id, image_path, mask_path in pairs
    }
    results = {
        "model": str(args.model),
        "task": args.task if args.task == "vessels" else f"lesions:{args.lesion}",
        "num_images": len(per_image),
        "threshold": args.threshold,
        "per_image": per_image,
        **summarize(per_image),
    }

    print(f"{results['task']}: {results['num_images']} images @ threshold {args.threshold}")
    for key, value in summarize(per_image).items():
        print(f"  {key:<16}{value:.4f}")

    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(results, indent=2))
        print(f"Wrote {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
