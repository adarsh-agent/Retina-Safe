"""Train the retinal vessel segmentation model on DRIVE.

DRIVE only holds 20 annotated training images, so the model is trained on
random patches cropped from the full-resolution photographs; at inference time
the same U-Net is applied to whole images.

Usage::

    python -m Backend.training.train_vessel_model --epochs 40 --patch-size 96

Nothing is trained on import; run the module explicitly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence, Tuple

import tensorflow as tf

from Backend.datasets.drive import DriveDataset, DriveSample
from Backend.training.train_lesion_model import build_unet, dice_bce_loss, dice_coefficient

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "models_research" / "vessels"


def decode_pair(image_path: tf.Tensor, vessel_path: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read a fundus image and its vessel annotation as float tensors in [0, 1]."""
    image = tf.io.decode_image(tf.io.read_file(image_path), channels=3, expand_animations=False)
    image = tf.cast(image, tf.float32) / 255.0
    mask = tf.io.decode_image(tf.io.read_file(vessel_path), channels=1, expand_animations=False)
    mask = tf.cast(mask > 0, tf.float32)
    return image, mask


def random_patch(
    image: tf.Tensor, mask: tf.Tensor, patch_size: int
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Crop the same random ``patch_size`` square out of ``image`` and ``mask``."""
    stacked = tf.concat([image, mask], axis=-1)
    cropped = tf.image.random_crop(stacked, size=(patch_size, patch_size, 4))
    cropped = tf.image.random_flip_left_right(cropped)
    return cropped[..., :3], cropped[..., 3:]


def center_patch(
    image: tf.Tensor, mask: tf.Tensor, patch_size: int
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Crop the central ``patch_size`` square, used for a stable validation signal."""
    stacked = tf.concat([image, mask], axis=-1)
    shape = tf.shape(stacked)
    top = (shape[0] - patch_size) // 2
    left = (shape[1] - patch_size) // 2
    cropped = tf.image.crop_to_bounding_box(stacked, top, left, patch_size, patch_size)
    return cropped[..., :3], cropped[..., 3:]


def make_dataset(
    samples: Sequence[DriveSample],
    patch_size: int,
    batch_size: int,
    patches_per_image: int,
    training: bool,
) -> tf.data.Dataset:
    """Build a batched ``tf.data`` pipeline of (patch, mask patch) pairs."""
    images = [str(sample.image_path) for sample in samples]
    vessels = [str(sample.vessel_path) for sample in samples]
    dataset = tf.data.Dataset.from_tensor_slices((images, vessels))
    dataset = dataset.map(decode_pair, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.repeat(patches_per_image).shuffle(
            len(images) * 4, seed=123, reshuffle_each_iteration=True
        )
        dataset = dataset.map(
            lambda image, mask: random_patch(image, mask, patch_size),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        dataset = dataset.map(
            lambda image, mask: center_patch(image, mask, patch_size),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the DRIVE vessel segmentation model.")
    parser.add_argument("--root", default=None, help="Override data/drive/")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--patches-per-image", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--base-filters", type=int, default=16)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    tf.keras.utils.set_random_seed(args.seed)

    train_samples = DriveDataset(split="training", root=args.root).annotated
    val_samples = DriveDataset(split="test", root=args.root).annotated
    if not train_samples:
        print("DRIVE training split has no annotated images.")
        return 1
    print(f"DRIVE: {len(train_samples)} train / {len(val_samples)} validation images")

    train_ds = make_dataset(
        train_samples, args.patch_size, args.batch_size, args.patches_per_image, training=True
    )
    val_ds = make_dataset(val_samples, args.patch_size, args.batch_size, 1, training=False)

    model = build_unet((args.patch_size, args.patch_size, 3), base_filters=args.base_filters)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.learning_rate),
        loss=dice_bce_loss,
        metrics=[dice_coefficient],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "vessel_unet.keras"
    model.fit(
        train_ds,
        validation_data=val_ds if val_samples else None,
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(checkpoint_path, save_best_only=bool(val_samples)),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="loss", patience=5, factor=0.5),
        ],
    )
    print(f"Saved model to {checkpoint_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
