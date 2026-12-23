"""Image transform builders and split hash-leakage verification."""

from __future__ import annotations

from typing import Iterable, Set


def get_train_transforms(img_size: int = 48, in_channels: int = 1):
    """Return torchvision augmentation pipeline for training images."""
    from torchvision import transforms

    if in_channels == 1:
        mean, std = (0.5,), (0.5,)
    else:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_eval_transforms(img_size: int = 48, in_channels: int = 1):
    """Return deterministic torchvision transform pipeline for validation/test."""
    from torchvision import transforms

    if in_channels == 1:
        mean, std = (0.5,), (0.5,)
    else:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def verify_no_hash_overlap(
    train_hashes: Iterable[str],
    val_hashes: Iterable[str],
    raise_on_overlap: bool = True,
) -> Set[str]:
    """Check for exact-duplicate content hashes shared across train and val.

    Returns the set of overlapping hashes. Raises ValueError when overlaps exist
    and raise_on_overlap is True.
    """
    overlap = set(train_hashes).intersection(set(val_hashes))
    if overlap and raise_on_overlap:
        sample = ", ".join(sorted(overlap)[:5])
        raise ValueError(
            f"Data leakage detected: {len(overlap)} overlapping SHA-256 hash(es) "
            f"between train and validation splits (sample: {sample})."
        )
    return overlap
