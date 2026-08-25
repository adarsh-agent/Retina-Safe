"""Shared helpers for the RetinaSafe dataset loaders.

Keeps path resolution and CSV parsing in one place so every dataset module
behaves the same way and gives the same actionable error message when the raw
data has not been placed on disk yet.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

IMAGE_EXTENSIONS: Sequence[str] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".ppm")

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"


class DatasetNotFoundError(FileNotFoundError):
    """Raised when a dataset directory or file is missing from ``data/``."""


def dataset_root(name: str, root: Path | str | None = None) -> Path:
    """Return the directory holding the raw files of dataset ``name``.

    ``root`` overrides the default ``<repo>/data/<name>`` location, which is
    useful when the datasets live on an external drive.
    """
    path = Path(root) if root is not None else DATA_ROOT / name
    return path.expanduser().resolve()


def require_dir(path: Path, hint: str) -> Path:
    """Return ``path`` if it is an existing directory, otherwise explain how to fix it."""
    if not path.is_dir():
        raise DatasetNotFoundError(f"Missing directory: {path}\n{hint}")
    return path


def require_file(path: Path, hint: str) -> Path:
    """Return ``path`` if it is an existing file, otherwise explain how to fix it."""
    if not path.is_file():
        raise DatasetNotFoundError(f"Missing file: {path}\n{hint}")
    return path


def list_images(directory: Path) -> List[Path]:
    """Return every image file directly inside ``directory``, sorted by name."""
    return sorted(
        entry
        for entry in directory.iterdir()
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_image(directory: Path, stem: str) -> Path | None:
    """Return the image in ``directory`` whose file name (without suffix) is ``stem``."""
    for extension in IMAGE_EXTENSIONS:
        candidate = directory / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    return None


def read_csv_rows(path: Path) -> Iterator[Dict[str, str]]:
    """Yield the rows of ``path`` as dictionaries with stripped keys and values."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            yield {
                (key or "").strip(): (value or "").strip()
                for key, value in row.items()
            }


def class_distribution(labels: Sequence[int]) -> Dict[int, int]:
    """Return how many times each label occurs, ordered by label value."""
    counts: Dict[int, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))
