"""Train the 5-class diabetic retinopathy severity classifier on APTOS 2019.

Mirrors the MobileNetV2 transfer-learning setup already used by the per-disease
models in ``Backend/<Disease>/src/train.py``, but predicts the full ICDR scale
(0-4) instead of a binary yes/no outcome.

Usage::

    python -m Backend.training.train_dr_classifier --epochs 10 --batch-size 32

Nothing is trained on import; run the module explicitly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence, Tuple

import tensorflow as tf
from tensorflow.keras import layers, models

from Backend.datasets.aptos import GRADES, AptosDataset, AptosSample

IMG_SIZE: Tuple[int, int] = (224, 224)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "models_research" / "dr_classifier"


def decode_image(path: tf.Tensor, image_size: Tuple[int, int]) -> tf.Tensor:
    """Read, resize and scale a fundus image to the [-1, 1] range MobileNetV2 expects."""
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image = tf.image.resize(image, image_size)
    return (image / 127.5) - 1.0


def make_dataset(
    samples: Sequence[AptosSample],
    image_size: Tuple[int, int],
    batch_size: int,
    training: bool,
) -> tf.data.Dataset:
    """Build a batched ``tf.data`` pipeline over ``samples``."""
    paths = [str(sample.image_path) for sample in samples]
    labels = [sample.grade for sample in samples]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(paths), seed=123, reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda path, label: (decode_image(path, image_size), label),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if training:
        dataset = dataset.map(
            lambda image, label: (tf.image.random_flip_left_right(image), label),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(num_classes: int = len(GRADES), dropout: float = 0.2) -> tf.keras.Model:
    """Return a MobileNetV2 classifier with a frozen ImageNet backbone."""
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    backbone.trainable = False
    return models.Sequential(
        [
            layers.Input(shape=(*IMG_SIZE, 3)),
            backbone,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(dropout),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="dr_classifier",
    )


def class_weights(samples: Sequence[AptosSample], num_classes: int = len(GRADES)) -> dict:
    """Return inverse-frequency weights so rare severity grades are not ignored."""
    counts = {grade: 0 for grade in range(num_classes)}
    for sample in samples:
        counts[sample.grade] = counts.get(sample.grade, 0) + 1
    total = sum(counts.values())
    return {
        grade: total / (num_classes * count) if count else 0.0
        for grade, count in counts.items()
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the APTOS DR severity classifier.")
    parser.add_argument("--root", default=None, help="Override data/aptos/")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    tf.keras.utils.set_random_seed(args.seed)

    dataset = AptosDataset(root=args.root)
    train_samples, val_samples = dataset.split(args.validation_fraction, args.seed)
    print(f"APTOS: {len(train_samples)} train / {len(val_samples)} validation images")

    train_ds = make_dataset(train_samples, IMG_SIZE, args.batch_size, training=True)
    val_ds = make_dataset(val_samples, IMG_SIZE, args.batch_size, training=False)

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "dr_classifier.keras"
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights(train_samples),
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint_path, monitor="val_accuracy", save_best_only=True
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=3, restore_best_weights=True
            ),
        ],
    )

    (args.output_dir / "history.json").write_text(
        json.dumps({key: [float(v) for v in values] for key, values in history.history.items()}, indent=2)
    )
    print(f"Saved best model to {checkpoint_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
