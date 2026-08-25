"""APTOS 2019 diabetic retinopathy grading dataset.

The dataset is a single folder of fundus photographs plus a CSV mapping every
image id to an ICDR severity grade between 0 (no DR) and 4 (proliferative DR).

Expected layout::

    data/aptos/
      train.csv                 # columns: id_code, diagnosis
      train_images/<id>.png

Nothing is downloaded here; place the Kaggle archive under ``data/aptos/``
first (the folder is git-ignored).
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

from .common import (
    DatasetNotFoundError,
    class_distribution,
    dataset_root,
    find_image,
    read_csv_rows,
    require_dir,
    require_file,
)

GRADES: Dict[int, str] = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}

_HINT = (
    "Download the APTOS 2019 archive and extract it into data/aptos/ so that "
    "data/aptos/train.csv and data/aptos/train_images/ exist."
)


@dataclass(frozen=True)
class AptosSample:
    """A single fundus image and its DR severity grade."""

    image_id: str
    image_path: Path
    grade: int

    @property
    def grade_name(self) -> str:
        return GRADES.get(self.grade, "Unknown")


class AptosDataset:
    """Index of the APTOS images available on disk.

    The dataset only resolves paths and labels; decoding images is left to the
    training pipeline so the loader stays free of heavy dependencies.
    """

    name = "aptos"

    def __init__(
        self,
        root: Path | str | None = None,
        labels_file: str = "train.csv",
        images_dir: str = "train_images",
        skip_missing_images: bool = False,
    ) -> None:
        self.root = dataset_root(self.name, root)
        require_dir(self.root, _HINT)
        self.labels_path = require_file(self.root / labels_file, _HINT)
        self.images_dir = require_dir(self.root / images_dir, _HINT)
        self.samples: List[AptosSample] = self._index(skip_missing_images)

    def _index(self, skip_missing_images: bool) -> List[AptosSample]:
        samples: List[AptosSample] = []
        for row in read_csv_rows(self.labels_path):
            image_id = row.get("id_code", "")
            if not image_id:
                continue
            image_path = find_image(self.images_dir, image_id)
            if image_path is None:
                if skip_missing_images:
                    continue
                raise DatasetNotFoundError(
                    f"No image found for id_code '{image_id}' in {self.images_dir}"
                )
            samples.append(
                AptosSample(
                    image_id=image_id,
                    image_path=image_path,
                    grade=int(row["diagnosis"]),
                )
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> AptosSample:
        return self.samples[index]

    def __iter__(self) -> Iterator[AptosSample]:
        return iter(self.samples)

    @property
    def image_paths(self) -> List[Path]:
        return [sample.image_path for sample in self.samples]

    @property
    def labels(self) -> List[int]:
        return [sample.grade for sample in self.samples]

    def distribution(self) -> Dict[int, int]:
        """Return the number of images per severity grade."""
        return class_distribution(self.labels)

    def split(
        self, validation_fraction: float = 0.2, seed: int = 123
    ) -> Tuple[List[AptosSample], List[AptosSample]]:
        """Return a deterministic, grade-stratified train/validation split."""
        rng = random.Random(seed)
        by_grade: Dict[int, List[AptosSample]] = {}
        for sample in self.samples:
            by_grade.setdefault(sample.grade, []).append(sample)

        train: List[AptosSample] = []
        validation: List[AptosSample] = []
        for grade in sorted(by_grade):
            group = sorted(by_grade[grade], key=lambda sample: sample.image_id)
            rng.shuffle(group)
            cut = int(round(len(group) * validation_fraction))
            validation.extend(group[:cut])
            train.extend(group[cut:])
        return train, validation


def summarize(dataset: AptosDataset) -> str:
    """Return a human readable one-paragraph summary of ``dataset``."""
    lines = [f"APTOS: {len(dataset)} images from {dataset.root}"]
    for grade, count in dataset.distribution().items():
        lines.append(f"  grade {grade} ({GRADES.get(grade, '?')}): {count}")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None, help="Override data/aptos/")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    print(summarize(AptosDataset(root=args.root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
