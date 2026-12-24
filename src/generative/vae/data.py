
"""PACS data pipeline for unconditional VAE training."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

from torchvision import transforms

from src.data.pacs_dataset import (
    PACSImageDataset,
    PACSSample,
    read_official_split,
)


class VAEDataError(ValueError):
    """Raised when VAE data configuration is invalid."""


def build_vae_transforms(
    image_size: int = 224,
) -> tuple[Callable, Callable]:
    """Build independent VAE train and validation transforms.

    Both transforms return RGB tensors in [0, 1].
    No ImageNet normalization is applied.
    """

    if isinstance(image_size, bool) or not isinstance(image_size, int):
        raise VAEDataError("image_size must be an integer.")

    if image_size <= 0 or image_size % 32 != 0:
        raise VAEDataError(
            "image_size must be a positive multiple of 32."
        )

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            image_size,
            scale=(0.8, 1.0),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])

    validation_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    return train_transform, validation_transform


def build_vae_lodo_datasets(
    *,
    held_out_domain: str,
    domains: Sequence[str],
    classes: Sequence[str],
    split_directory: str | Path,
    image_root: str | Path,
    dataset_root: str | Path,
    image_size: int = 224,
) -> dict[str, PACSImageDataset]:
    """Build source-only VAE train and validation datasets.

    Training uses official source-domain train splits.
    Validation uses official source-domain crossval splits.

    The held-out target domain is excluded completely:
    its train, crossval, and test split files are never opened.
    """

    if not isinstance(domains, Sequence) or isinstance(domains, (str, bytes)):
        raise VAEDataError("domains must be a sequence of domain names.")

    if not isinstance(classes, Sequence) or isinstance(classes, (str, bytes)):
        raise VAEDataError("classes must be a sequence of class names.")

    if not domains or not classes:
        raise VAEDataError("domains and classes cannot be empty.")

    if len(set(domains)) != len(domains):
        raise VAEDataError("domains must not contain duplicates.")

    if len(set(classes)) != len(classes):
        raise VAEDataError("classes must not contain duplicates.")

    if held_out_domain not in domains:
        raise VAEDataError(
            f"Unknown held-out domain {held_out_domain!r}."
        )

    source_domains = [
        domain for domain in domains
        if domain != held_out_domain
    ]

    if not source_domains:
        raise VAEDataError(
            "At least one source domain is required."
        )

    train_transform, validation_transform = build_vae_transforms(
        image_size
    )

    train_records: list[PACSSample] = []
    validation_records: list[PACSSample] = []

    for domain in source_domains:
        train_records.extend(
            read_official_split(
                domain=domain,
                split="train",
                split_directory=split_directory,
                image_root=image_root,
                dataset_root=dataset_root,
                classes=classes,
            )
        )

        validation_records.extend(
            read_official_split(
                domain=domain,
                split="crossval",
                split_directory=split_directory,
                image_root=image_root,
                dataset_root=dataset_root,
                classes=classes,
            )
        )

    return {
        "train": PACSImageDataset(
            train_records,
            transform=train_transform,
        ),
        "validation": PACSImageDataset(
            validation_records,
            transform=validation_transform,
        ),
    }
