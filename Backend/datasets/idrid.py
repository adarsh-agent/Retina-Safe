"""IDRiD lesion segmentation dataset (Indian Diabetic Retinopathy Image Dataset).

IDRiD ships fundus images together with per-lesion binary masks. RetinaSafe
uses the segmentation subset to train the lesion model (microaneurysms,
haemorrhages, hard and soft exudates) and, optionally, the optic disc mask.

Expected layout (mask folder names are matched case-insensitively and may keep
the original ``1. Microaneurysms`` style prefixes)::

    data/idrid/
      images/<id>.jpg
      masks/microaneurysms/<id>_MA.tif
      masks/haemorrhages/<id>_HE.tif
      masks/hard_exudates/<id>_EX.tif
      masks/soft_exudates/<id>_SE.tif
      masks/optic_disc/<id>_OD.tif
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

from .common import dataset_root, list_images, require_dir

LESION_TYPES: Sequence[str] = (
    "microaneurysms",
    "haemorrhages",
    "hard_exudates",
    "soft_exudates",
    "optic_disc",
)

_HINT = (
    "Extract the IDRiD segmentation subset into data/idrid/ so that "
    "data/idrid/images/ and data/idrid/masks/<lesion>/ exist."
)


def _normalize(name: str) -> str:
    """Return a comparable folder key ('1. Microaneurysms' -> 'microaneurysms')."""
    cleaned = name.lower().replace("-", " ").replace("_", " ")
    cleaned = cleaned.split(".", 1)[-1] if cleaned[:1].isdigit() else cleaned
    return "_".join(cleaned.split())


@dataclass(frozen=True)
class IdridSample:
    """A fundus image and the lesion masks that exist for it."""

    image_id: str
    image_path: Path
    masks: Dict[str, Path] = field(default_factory=dict)

    def has(self, lesion: str) -> bool:
        return lesion in self.masks

    @property
    def lesions(self) -> List[str]:
        return sorted(self.masks)


class IdridDataset:
    """Index of IDRiD images and their available lesion masks.

    Images without a mask for a given lesion are kept: an absent mask means the
    lesion is not present, which the training pipeline treats as an empty mask.
    """

    name = "idrid"

    def __init__(
        self,
        root: Path | str | None = None,
        images_dir: str = "images",
        masks_dir: str = "masks",
        lesions: Sequence[str] = LESION_TYPES,
    ) -> None:
        self.root = dataset_root(self.name, root)
        require_dir(self.root, _HINT)
        self.images_dir = require_dir(self.root / images_dir, _HINT)
        self.masks_dir = require_dir(self.root / masks_dir, _HINT)
        self.lesions = tuple(lesions)
        self._mask_dirs = self._resolve_mask_dirs()
        self.samples: List[IdridSample] = self._index()

    def _resolve_mask_dirs(self) -> Dict[str, Path]:
        available = {
            _normalize(entry.name): entry
            for entry in self.masks_dir.iterdir()
            if entry.is_dir()
        }
        return {lesion: available[lesion] for lesion in self.lesions if lesion in available}

    def _index(self) -> List[IdridSample]:
        masks_by_id: Dict[str, Dict[str, Path]] = {}
        for lesion, directory in self._mask_dirs.items():
            for mask_path in list_images(directory):
                image_id = mask_path.stem.rsplit("_", 1)[0]
                masks_by_id.setdefault(image_id, {})[lesion] = mask_path

        return [
            IdridSample(
                image_id=image_path.stem,
                image_path=image_path,
                masks=masks_by_id.get(image_path.stem, {}),
            )
            for image_path in list_images(self.images_dir)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> IdridSample:
        return self.samples[index]

    def __iter__(self) -> Iterator[IdridSample]:
        return iter(self.samples)

    def with_lesion(self, lesion: str) -> List[IdridSample]:
        """Return only the samples that carry a mask for ``lesion``."""
        return [sample for sample in self.samples if sample.has(lesion)]

    def mask_counts(self) -> Dict[str, int]:
        """Return the number of available masks per lesion type."""
        return {lesion: len(self.with_lesion(lesion)) for lesion in self.lesions}


def summarize(dataset: IdridDataset) -> str:
    """Return a human readable one-paragraph summary of ``dataset``."""
    lines = [f"IDRiD: {len(dataset)} images from {dataset.root}"]
    for lesion, count in dataset.mask_counts().items():
        lines.append(f"  {lesion}: {count} masks")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None, help="Override data/idrid/")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    print(summarize(IdridDataset(root=args.root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
