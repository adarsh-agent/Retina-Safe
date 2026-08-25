"""Sanity-check the APTOS dataset before any training run.

Run this after copying the APTOS files into ``data/aptos/``::

    python -m Backend.datasets.validate_aptos
    python -m Backend.datasets.validate_aptos --root /mnt/data/aptos --strict

Checks performed:
  * the labels CSV and the image folder exist;
  * every row in the CSV resolves to an image file;
  * every grade is a valid ICDR grade (0-4);
  * no duplicate image ids;
  * images on disk that are not referenced by the CSV are reported;
  * the per-grade class distribution and its imbalance ratio.

The script never modifies or downloads anything: it exits non-zero when a
problem is found so it can be wired into CI or a make target.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence

from .aptos import GRADES, AptosDataset
from .common import DatasetNotFoundError, list_images


def collect_issues(dataset: AptosDataset) -> List[str]:
    """Return a list of human readable problems found in ``dataset`` (empty if clean)."""
    issues: List[str] = []

    if not dataset.samples:
        issues.append("The labels file did not yield a single usable sample.")
        return issues

    seen: set[str] = set()
    duplicates: set[str] = set()
    for sample in dataset:
        if sample.image_id in seen:
            duplicates.add(sample.image_id)
        seen.add(sample.image_id)
        if sample.grade not in GRADES:
            issues.append(
                f"{sample.image_id}: grade {sample.grade} is outside the ICDR range 0-4."
            )

    if duplicates:
        issues.append(
            f"{len(duplicates)} duplicate id_code(s) in the labels file, "
            f"e.g. {sorted(duplicates)[:5]}"
        )

    missing_grades = [grade for grade in GRADES if grade not in dataset.distribution()]
    if missing_grades:
        issues.append(f"No images at all for grade(s): {missing_grades}")

    return issues


def unreferenced_images(dataset: AptosDataset) -> List[Path]:
    """Return images present in the folder but absent from the labels file."""
    referenced = {sample.image_path for sample in dataset}
    return [path for path in list_images(dataset.images_dir) if path not in referenced]


def report(dataset: AptosDataset, extras: Sequence[Path], issues: Sequence[str]) -> str:
    """Return the full validation report as text."""
    distribution = dataset.distribution()
    counts = list(distribution.values())
    lines = [
        "APTOS validation report",
        "=" * 23,
        f"root          : {dataset.root}",
        f"labels file   : {dataset.labels_path.name}",
        f"images folder : {dataset.images_dir.name}",
        f"samples       : {len(dataset)}",
        "",
        "Class distribution:",
    ]
    for grade, count in distribution.items():
        share = 100.0 * count / len(dataset)
        lines.append(f"  {grade} {GRADES.get(grade, '?'):<18} {count:>6}  ({share:5.1f}%)")
    if counts:
        lines.append(f"  imbalance ratio (max/min): {max(counts) / min(counts):.1f}x")

    lines.append("")
    lines.append(f"Images not referenced by the labels file: {len(extras)}")
    for path in extras[:10]:
        lines.append(f"  {path.name}")

    lines.append("")
    if issues:
        lines.append(f"FAILED with {len(issues)} issue(s):")
        lines.extend(f"  - {issue}" for issue in issues)
    else:
        lines.append("OK: dataset looks consistent.")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the local APTOS dataset.")
    parser.add_argument("--root", default=None, help="Override data/aptos/")
    parser.add_argument("--labels-file", default="train.csv")
    parser.add_argument("--images-dir", default="train_images")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Also fail when the folder holds images the labels file does not list.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        dataset = AptosDataset(
            root=args.root,
            labels_file=args.labels_file,
            images_dir=args.images_dir,
            skip_missing_images=False,
        )
    except DatasetNotFoundError as error:
        print(f"APTOS validation failed:\n{error}")
        return 1

    issues = collect_issues(dataset)
    extras = unreferenced_images(dataset)
    if args.strict and extras:
        issues.append(f"{len(extras)} image(s) on disk are missing from the labels file.")

    print(report(dataset, extras, issues))
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
