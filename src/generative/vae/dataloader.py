
"""DataLoader construction for source-only VAE experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from torch.utils.data import DataLoader

from src.data.pacs_dataloader import create_pacs_dataloader
from src.generative.vae.data import build_vae_lodo_datasets


class VAELoaderError(ValueError):
    """Raised when VAE DataLoader configuration is invalid."""


def build_vae_lodo_dataloaders(
    *,
    held_out_domain: str,
    domains: Sequence[str],
    classes: Sequence[str],
    split_directory: str | Path,
    image_root: str | Path,
    dataset_root: str | Path,
    batch_size: int,
    seed: int,
    image_size: int = 224,
    num_workers: int = 0,
    pin_memory: bool = True,
    persistent_workers: bool = False,
    prefetch_factor: int = 2,
) -> dict[str, DataLoader]:
    """Build reproducible source-training and validation DataLoaders."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise VAELoaderError("batch_size must be an integer.")

    if batch_size <= 0:
        raise VAELoaderError("batch_size must be positive.")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise VAELoaderError("seed must be a non-negative integer.")

    if isinstance(num_workers, bool) or not isinstance(num_workers, int):
        raise VAELoaderError("num_workers must be an integer.")

    if num_workers < 0:
        raise VAELoaderError("num_workers cannot be negative.")

    if not isinstance(pin_memory, bool):
        raise VAELoaderError("pin_memory must be a boolean.")

    if not isinstance(persistent_workers, bool):
        raise VAELoaderError(
            "persistent_workers must be a boolean."
        )

    if persistent_workers and num_workers == 0:
        raise VAELoaderError(
            "persistent_workers requires num_workers > 0."
        )

    datasets = build_vae_lodo_datasets(
        held_out_domain=held_out_domain,
        domains=domains,
        classes=classes,
        split_directory=split_directory,
        image_root=image_root,
        dataset_root=dataset_root,
        image_size=image_size,
    )

    return {
        "train": create_pacs_dataloader(
            datasets["train"],
            batch_size=batch_size,
            seed=seed,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        ),
        "validation": create_pacs_dataloader(
            datasets["validation"],
            batch_size=batch_size,
            seed=seed + 1,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        ),
    }
