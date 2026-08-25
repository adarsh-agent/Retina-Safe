"""Train a per-lesion segmentation model on IDRiD.

One model is trained per lesion type (microaneurysms, haemorrhages, hard and
soft exudates, optic disc) using a compact U-Net and a Dice + binary
cross-entropy loss, which copes with the very small positive area of lesion
masks.

Usage::

    python -m Backend.training.train_lesion_model --lesion hard_exudates --epochs 30

Nothing is trained on import; run the module explicitly.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Sequence, Tuple

import tensorflow as tf
from tensorflow.keras import layers, models

from Backend.datasets.idrid import LESION_TYPES, IdridDataset, IdridSample

IMG_SIZE: Tuple[int, int] = (512, 512)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "models_research" / "lesions"


def decode_image(path: tf.Tensor, image_size: Tuple[int, int]) -> tf.Tensor:
    """Read an RGB image and scale it to [0, 1]."""
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image = tf.image.resize(image, image_size)
    return image / 255.0


def decode_mask(path: tf.Tensor, image_size: Tuple[int, int]) -> tf.Tensor:
    """Read a binary mask, or return an empty mask when ``path`` is the empty string."""
    def _load() -> tf.Tensor:
        mask = tf.io.decode_image(tf.io.read_file(path), channels=1, expand_animations=False)
        mask = tf.image.resize(mask, image_size, method="nearest")
        return tf.cast(mask > 0, tf.float32)

    return tf.cond(
        tf.equal(path, ""),
        lambda: tf.zeros((*image_size, 1), tf.float32),
        _load,
    )


def make_dataset(
    samples: Sequence[IdridSample],
    lesion: str,
    image_size: Tuple[int, int],
    batch_size: int,
    training: bool,
) -> tf.data.Dataset:
    """Build a batched ``tf.data`` pipeline of (image, mask) pairs for ``lesion``."""
    images = [str(sample.image_path) for sample in samples]
    masks = [str(sample.masks.get(lesion, "")) if sample.has(lesion) else "" for sample in samples]
    dataset = tf.data.Dataset.from_tensor_slices((images, masks))
    if training:
        dataset = dataset.shuffle(len(images), seed=123, reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda image, mask: (decode_image(image, image_size), decode_mask(mask, image_size)),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_unet(input_shape: Tuple[int, int, int], base_filters: int = 32) -> tf.keras.Model:
    """Return a 4-level U-Net with a single sigmoid output channel."""
    inputs = layers.Input(shape=input_shape)

    skips: List[tf.Tensor] = []
    x = inputs
    for level in range(4):
        filters = base_filters * (2 ** level)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        skips.append(x)
        x = layers.MaxPooling2D()(x)

    bottleneck_filters = base_filters * 16
    x = layers.Conv2D(bottleneck_filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(bottleneck_filters, 3, padding="same", activation="relu")(x)

    for level in reversed(range(4)):
        filters = base_filters * (2 ** level)
        x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skips[level]])
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return models.Model(inputs, outputs, name="unet")


def dice_coefficient(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1.0) -> tf.Tensor:
    """Return the soft Dice coefficient, averaged over the batch."""
    y_true = tf.reshape(tf.cast(y_true, tf.float32), (tf.shape(y_true)[0], -1))
    y_pred = tf.reshape(tf.cast(y_pred, tf.float32), (tf.shape(y_pred)[0], -1))
    intersection = tf.reduce_sum(y_true * y_pred, axis=1)
    union = tf.reduce_sum(y_true, axis=1) + tf.reduce_sum(y_pred, axis=1)
    return tf.reduce_mean((2.0 * intersection + smooth) / (union + smooth))


def dice_bce_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Return binary cross-entropy plus (1 - Dice), a standard lesion segmentation loss."""
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce) + (1.0 - dice_coefficient(y_true, y_pred))


def split_samples(
    samples: Sequence[IdridSample], validation_fraction: float, seed: int
) -> Tuple[List[IdridSample], List[IdridSample]]:
    """Return a deterministic train/validation split of ``samples``."""
    ordered = sorted(samples, key=lambda sample: sample.image_id)
    random.Random(seed).shuffle(ordered)
    cut = int(round(len(ordered) * validation_fraction))
    return ordered[cut:], ordered[:cut]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an IDRiD lesion segmentation model.")
    parser.add_argument("--root", default=None, help="Override data/idrid/")
    parser.add_argument("--lesion", default="hard_exudates", choices=list(LESION_TYPES))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--only-annotated",
        action="store_true",
        help="Train only on images that actually carry a mask for the lesion.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    tf.keras.utils.set_random_seed(args.seed)

    dataset = IdridDataset(root=args.root)
    samples = dataset.with_lesion(args.lesion) if args.only_annotated else list(dataset)
    if not samples:
        print(f"No samples available for lesion '{args.lesion}'.")
        return 1

    train_samples, val_samples = split_samples(samples, args.validation_fraction, args.seed)
    print(f"IDRiD [{args.lesion}]: {len(train_samples)} train / {len(val_samples)} validation")

    train_ds = make_dataset(train_samples, args.lesion, IMG_SIZE, args.batch_size, training=True)
    val_ds = make_dataset(val_samples, args.lesion, IMG_SIZE, args.batch_size, training=False)

    model = build_unet((*IMG_SIZE, 3))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.learning_rate),
        loss=dice_bce_loss,
        metrics=[dice_coefficient],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / f"{args.lesion}_unet.keras"
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint_path, monitor="val_dice_coefficient", mode="max", save_best_only=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=4, factor=0.5),
        ],
    )
    print(f"Saved best model to {checkpoint_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
