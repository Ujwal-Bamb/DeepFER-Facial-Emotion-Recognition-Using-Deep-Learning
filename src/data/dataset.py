"""Dataset loaders and inverse-frequency class weight computation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.config import CLASS_TO_IDX, EMOTION_CLASSES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class EmotionDataset(Dataset):
    """Dataset supporting either folder-per-class layout or a CSV manifest.

    Manifest CSV columns expected: path,label (label can be class name or index).
    """

    def __init__(
        self,
        samples: Sequence[Tuple[Path, int]],
        transform: Optional[Callable] = None,
        in_channels: int = 1,
    ) -> None:
        self.samples: List[Tuple[Path, int]] = list(samples)
        self.transform = transform
        self.in_channels = in_channels

    @classmethod
    def from_folder(
        cls,
        root_dir: str | Path,
        classes: Sequence[str] = EMOTION_CLASSES,
        transform: Optional[Callable] = None,
        in_channels: int = 1,
    ) -> "EmotionDataset":
        """Build a dataset from root_dir/<class_name>/<image_file>."""
        root = Path(root_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Split directory not found: {root}")

        class_to_idx = {name: idx for idx, name in enumerate(classes)}
        samples: List[Tuple[Path, int]] = []
        for class_name in classes:
            class_dir = root / class_name
            if not class_dir.is_dir():
                continue
            label = class_to_idx[class_name]
            for path in sorted(class_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    samples.append((path, label))

        return cls(samples=samples, transform=transform, in_channels=in_channels)

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        base_dir: str | Path | None = None,
        classes: Sequence[str] = EMOTION_CLASSES,
        transform: Optional[Callable] = None,
        in_channels: int = 1,
    ) -> "EmotionDataset":
        """Build a dataset from a CSV manifest with columns: path,label."""
        manifest = Path(manifest_path)
        if not manifest.is_file():
            raise FileNotFoundError(f"Manifest file not found: {manifest}")

        class_to_idx = {name: idx for idx, name in enumerate(classes)}
        base = Path(base_dir) if base_dir is not None else manifest.parent
        samples: List[Tuple[Path, int]] = []

        with manifest.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                img_path = Path(row["path"])
                if not img_path.is_absolute():
                    img_path = base / img_path
                raw_label = row["label"].strip()
                if raw_label in class_to_idx:
                    label = class_to_idx[raw_label]
                else:
                    label = int(raw_label)
                samples.append((img_path, label))

        return cls(samples=samples, transform=transform, in_channels=in_channels)

    @property
    def targets(self) -> List[int]:
        """Return integer class labels for all samples."""
        return [label for _, label in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        mode = "L" if self.in_channels == 1 else "RGB"
        with Image.open(img_path) as img:
            img = img.convert(mode)
            if self.transform is not None:
                tensor = self.transform(img)
            else:
                arr = np.asarray(img, dtype=np.float32) / 255.0
                if arr.ndim == 2:
                    arr = arr[np.newaxis, :, :]
                else:
                    arr = np.transpose(arr, (2, 0, 1))
                tensor = torch.from_numpy(arr)
        return tensor, label


def compute_class_weights(
    targets: Sequence[int],
    num_classes: int = len(CLASS_TO_IDX),
) -> torch.Tensor:
    """Compute balanced inverse-frequency weights: N / (K * count_c).

    Classes with zero samples receive weight 0.0 to avoid division by zero.
    """
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes)
    total = float(counts.sum())
    weights = np.zeros(num_classes, dtype=np.float32)
    for idx, count in enumerate(counts):
        if count > 0:
            weights[idx] = total / (num_classes * float(count))
    return torch.from_numpy(weights)
