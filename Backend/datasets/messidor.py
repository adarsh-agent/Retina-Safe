"""Messidor-2 dataset, used by RetinaSafe as an external validation set.

Messidor-2 is never trained on: it measures how the APTOS-trained DR classifier
generalises to images acquired with different cameras and protocols. Grades use
the same 0-4 ICDR scale as APTOS.

Expected layout::

    data/messidor/
      messidor_data.csv         # columns: image_id (or image_name), adjudicated_dr_grade
      images/<image_id>.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

from .common import (
    class_distribution,
    dataset_root,
    find_image,
    read_csv_rows,
    require_dir,
    require_file,
)

ID_COLUMNS: Sequence[str] = ("image_id", "image_name", "image", "id_code")
GRADE_COLUMNS: Sequence[str] = ("adjudicated_dr_grade", "dr_grade", "diagnosis", "grade")

_HINT = (
    "Place Messidor-2 under data/messidor/ so that data/messidor/messidor_data.csv "
    "and data/messidor/images/ exist."
)


def _pick(row: Dict[str, str], candidates: Sequence[str]) -> str | None:
    """Return the first non-empty value in ``row`` among ``candidates``."""
    for column in candidates:
        value = row.get(column)
        if value:
            return value
    return None


@dataclass(frozen=True)
class MessidorSample:
    """A Messidor-2 fundus image and its adjudicated DR grade."""

    image_id: str
    image_path: Path
    grade: int


class MessidorDataset:
    """Index of the Messidor-2 images that are gradable and present on disk.

    Rows whose grade is missing (ungradable images) are skipped, since external
    validation metrics must only be computed on images with a reference grade.
    """

    name = "messidor"

    def __init__(
        self,
        root: Path | str | None = None,
        labels_file: str = "messidor_data.csv",
        images_dir: str = "images",
    ) -> None:
        self.root = dataset_root(self.name, root)
        require_dir(self.root, _HINT)
        self.labels_path = require_file(self.root / labels_file, _HINT)
        self.images_dir = require_dir(self.root / images_dir, _HINT)
        self.skipped: List[str] = []
        self.samples: List[MessidorSample] = self._index()

    def _index(self) -> List[MessidorSample]:
        samples: List[MessidorSample] = []
        for row in read_csv_rows(self.labels_path):
            raw_id = _pick(row, ID_COLUMNS)
            raw_grade = _pick(row, GRADE_COLUMNS)
            if not raw_id:
                continue
            image_id = Path(raw_id).stem
            image_path = find_image(self.images_dir, image_id)
            if image_path is None or raw_grade is None:
                self.skipped.append(image_id)
                continue
            samples.append(
                MessidorSample(
                    image_id=image_id,
                    image_path=image_path,
                    grade=int(float(raw_grade)),
                )
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> MessidorSample:
        return self.samples[index]

    def __iter__(self) -> Iterator[MessidorSample]:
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


def summarize(dataset: MessidorDataset) -> str:
    """Return a human readable one-paragraph summary of ``dataset``."""
    lines = [
        f"Messidor-2: {len(dataset)} gradable images from {dataset.root} "
        f"({len(dataset.skipped)} skipped)"
    ]
    for grade, count in dataset.distribution().items():
        lines.append(f"  grade {grade}: {count}")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None, help="Override data/messidor/")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    print(summarize(MessidorDataset(root=args.root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
