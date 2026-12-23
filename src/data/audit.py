"""Dataset quality audit: corruption check, resolutions, SHA-256 dedup, leakage."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from PIL import Image, UnidentifiedImageError

from src.config import EMOTION_CLASSES
from src.data.transforms import verify_no_hash_overlap

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _iter_split_images(
    split_dir: Path,
    classes: Sequence[str],
) -> Iterable[Tuple[str, Path]]:
    """Yield (class_name, image_path) directly inside each class folder."""
    for class_name in classes:
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            continue
        for entry in sorted(class_dir.iterdir()):
            if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
                yield class_name, entry


def audit_split(
    split_dir: Path,
    classes: Sequence[str] = EMOTION_CLASSES,
) -> Tuple[Dict[str, object], Dict[str, List[str]]]:
    """Audit a single split directory (e.g. train or validation).

    Returns a summary dictionary and a mapping of sha256 -> list of file paths.
    """
    class_counts: Dict[str, int] = {name: 0 for name in classes}
    resolutions: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    corrupt_files: List[str] = []
    hash_to_paths: Dict[str, List[str]] = defaultdict(list)

    for class_name, img_path in _iter_split_images(split_dir, classes):
        try:
            with Image.open(img_path) as img:
                img.verify()
            with Image.open(img_path) as img:
                width, height = img.size
                resolutions[f"{width}x{height}"] += 1
                modes[img.mode] += 1
        except (UnidentifiedImageError, OSError, ValueError):
            corrupt_files.append(str(img_path))
            continue

        file_hash = compute_sha256(img_path)
        hash_to_paths[file_hash].append(str(img_path))
        class_counts[class_name] += 1

    duplicate_groups = {
        h: paths for h, paths in hash_to_paths.items() if len(paths) > 1
    }
    duplicate_extra_count = sum(len(paths) - 1 for paths in duplicate_groups.values())

    summary: Dict[str, object] = {
        "split_dir": str(split_dir),
        "total_valid_images": sum(class_counts.values()),
        "corrupt_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "class_counts": class_counts,
        "unique_hashes": len(hash_to_paths),
        "duplicate_group_count": len(duplicate_groups),
        "duplicate_extra_files": duplicate_extra_count,
        "top_resolutions": dict(resolutions.most_common(10)),
        "color_modes": dict(modes),
    }
    return summary, dict(hash_to_paths)


def run_audit(
    data_dir: Path,
    output_json: Path | None = None,
    classes: Sequence[str] = EMOTION_CLASSES,
    train_split: str = "train",
    val_split: str = "validation",
) -> Dict[str, object]:
    """Run full audit across train and validation splits and check leakage."""
    train_summary, train_hashes = audit_split(data_dir / train_split, classes=classes)
    val_summary, val_hashes = audit_split(data_dir / val_split, classes=classes)

    overlap_hashes = verify_no_hash_overlap(
        set(train_hashes.keys()),
        set(val_hashes.keys()),
        raise_on_overlap=False,
    )
    overlap_examples = [
        {
            "sha256": h,
            "train_paths": train_hashes[h],
            "val_paths": val_hashes[h],
        }
        for h in sorted(overlap_hashes)[:20]
    ]

    report: Dict[str, object] = {
        "data_dir": str(data_dir),
        "classes": list(classes),
        "splits": {
            train_split: train_summary,
            val_split: val_summary,
        },
        "leakage_check": {
            "overlapping_hash_count": len(overlap_hashes),
            "sample_overlaps": overlap_examples,
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit FER image dataset splits.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("../images"),
        help="Path containing train/ and validation/ folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/audit_report.json"),
        help="Destination path for the JSON audit report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_audit(args.data_dir, output_json=args.output)
    leakage = report["leakage_check"]
    print(f"Audit written to {args.output}")
    print(f"Overlapping SHA-256 hashes: {leakage['overlapping_hash_count']}")


if __name__ == "__main__":
    main()
