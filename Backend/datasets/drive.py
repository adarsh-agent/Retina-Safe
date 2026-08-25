"""DRIVE retinal vessel segmentation dataset.

DRIVE provides 40 fundus photographs with manual vessel annotations and a
field-of-view mask per image, split into a training and a test half.

Expected layout::

    data/drive/
      training/images/21_training.tif
      training/1st_manual/21_manual1.gif
      training/mask/21_training_mask.gif
      test/images/01_test.tif
      test/1st_manual/01_manual1.gif
      test/mask/01_test_mask.gif
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Sequence

from .common import dataset_root, find_image, list_images, require_dir

SPLITS: Sequence[str] = ("training", "test")

_HINT = (
    "Extract the DRIVE archive into data/drive/ so that "
    "data/drive/training/images/ and data/drive/test/images/ exist."
)


@dataclass(frozen=True)
class DriveSample:
    """A fundus image with its vessel annotation and field-of-view mask."""

    image_id: str
    split: str
    image_path: Path
    vessel_path: Path | None
    fov_mask_path: Path | None

    @property
    def is_annotated(self) -> bool:
        return self.vessel_path is not None


class DriveDataset:
    """Index of one DRIVE split (``training`` or ``test``)."""

    name = "drive"

    def __init__(
        self,
        split: str = "training",
        root: Path | str | None = None,
        annotator: int = 1,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.split = split
        self.annotator = annotator
        self.root = dataset_root(self.name, root)
        require_dir(self.root, _HINT)
        self.split_dir = require_dir(self.root / split, _HINT)
        self.images_dir = require_dir(self.split_dir / "images", _HINT)
        self.vessels_dir = self.split_dir / f"{annotator}st_manual"
        self.fov_dir = self.split_dir / "mask"
        self.samples: List[DriveSample] = self._index()

    def _index(self) -> List[DriveSample]:
        samples: List[DriveSample] = []
        for image_path in list_images(self.images_dir):
            image_id = image_path.stem.split("_", 1)[0]
            vessel_path = (
                find_image(self.vessels_dir, f"{image_id}_manual{self.annotator}")
                if self.vessels_dir.is_dir()
                else None
            )
            fov_mask_path = (
                find_image(self.fov_dir, f"{image_path.stem}_mask")
                if self.fov_dir.is_dir()
                else None
            )
            samples.append(
                DriveSample(
                    image_id=image_id,
                    split=self.split,
                    image_path=image_path,
                    vessel_path=vessel_path,
                    fov_mask_path=fov_mask_path,
                )
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> DriveSample:
        return self.samples[index]

    def __iter__(self) -> Iterator[DriveSample]:
        return iter(self.samples)

    @property
    def annotated(self) -> List[DriveSample]:
        """Return only the samples that have a manual vessel annotation."""
        return [sample for sample in self.samples if sample.is_annotated]


def summarize(dataset: DriveDataset) -> str:
    """Return a human readable one-paragraph summary of ``dataset``."""
    return (
        f"DRIVE [{dataset.split}]: {len(dataset)} images from {dataset.root}, "
        f"{len(dataset.annotated)} with vessel annotations"
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None, help="Override data/drive/")
    parser.add_argument("--split", default="training", choices=list(SPLITS))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    print(summarize(DriveDataset(split=args.split, root=args.root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
