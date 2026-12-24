
"""Checkpoint integration for ShiftForge VAE training."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn

from src.deep_learning.training.checkpoint import (
    CheckpointManager,
)
from src.generative.vae.trainer import VAETrainerError


class VAECheckpointError(RuntimeError):
    """Raised when VAE checkpoint operations are invalid."""


class VAECheckpointController:
    """Manage best/last VAE checkpoints and exact epoch-boundary resume."""

    REQUIRED_METRICS = (
        "total_loss",
        "reconstruction_loss",
        "kl_loss",
        "samples",
        "batches",
    )

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)

        self.manager = CheckpointManager(
            checkpoint_dir=self.checkpoint_dir,
            best_metric="validation_total_loss",
            mode="min",
        )

    @staticmethod
    def _validate_epoch_metrics(
        metrics: Mapping[str, Any],
        split_name: str,
    ) -> dict[str, float]:
        if not isinstance(metrics, Mapping):
            raise VAECheckpointError(
                f"{split_name} metrics must be a mapping."
            )

        validated: dict[str, float] = {}

        for key in VAECheckpointController.REQUIRED_METRICS:
            if key not in metrics:
                raise VAECheckpointError(
                    f"{split_name} metrics are missing '{key}'."
                )

            value = metrics[key]

            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise VAECheckpointError(
                    f"{split_name} metric '{key}' must be numeric."
                )

            value = float(value)

            if not math.isfinite(value):
                raise VAECheckpointError(
                    f"{split_name} metric '{key}' must be finite."
                )

            if key in {"samples", "batches"}:
                if value <= 0 or not value.is_integer():
                    raise VAECheckpointError(
                        f"{split_name} metric '{key}' must be a positive integer."
                    )

            elif value < 0:
                raise VAECheckpointError(
                    f"{split_name} metric '{key}' cannot be negative."
                )

            validated[key] = value

        return validated

    @staticmethod
    def _validate_history(
        history: list[dict[str, Any]],
        current_entry: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if not isinstance(history, list):
            raise VAECheckpointError("history must be a list.")

        clean_history = []

        for entry in history:
            if not isinstance(entry, dict):
                raise VAECheckpointError(
                    "Every history entry must be a dictionary."
                )
            clean_history.append(dict(entry))

        if clean_history:
            last_epoch = clean_history[-1].get("epoch")
            if (
                isinstance(last_epoch, bool)
                or not isinstance(last_epoch, int)
                or current_entry["epoch"] != last_epoch + 1
            ):
                raise VAECheckpointError(
                    "Current epoch must immediately follow the history."
                )
        elif current_entry["epoch"] != 1:
            raise VAECheckpointError(
                "New checkpoint history must begin at epoch 1."
            )

        clean_history.append(dict(current_entry))
        return clean_history

    def save_epoch(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        train_metrics: Mapping[str, Any],
        validation_metrics: Mapping[str, Any],
        history: list[dict[str, Any]],
        train_dataloader: Any,
    ) -> dict[str, Path | None]:
        """Save best and last checkpoints after a completed epoch."""

        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
            raise VAECheckpointError(
                "epoch must be a positive integer."
            )

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch nn.Module.")

        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer.")

        if not hasattr(train_dataloader, "generator"):
            raise VAECheckpointError(
                "Training DataLoader must expose a generator."
            )

        generator = train_dataloader.generator

        if not isinstance(generator, torch.Generator):
            raise VAECheckpointError(
                "Training DataLoader generator is missing or invalid."
            )

        train = self._validate_epoch_metrics(
            train_metrics, "training"
        )
        validation = self._validate_epoch_metrics(
            validation_metrics, "validation"
        )

        checkpoint_metrics = {
            "train_total_loss": train["total_loss"],
            "train_reconstruction_loss": train["reconstruction_loss"],
            "train_kl_loss": train["kl_loss"],
            "validation_total_loss": validation["total_loss"],
            "validation_reconstruction_loss": validation[
                "reconstruction_loss"
            ],
            "validation_kl_loss": validation["kl_loss"],
        }

        history_entry = {
            "epoch": epoch,
            **checkpoint_metrics,
            "train_samples": int(train["samples"]),
            "validation_samples": int(validation["samples"]),
            "train_batches": int(train["batches"]),
            "validation_batches": int(validation["batches"]),
        }

        updated_history = self._validate_history(
            history,
            history_entry,
        )

        # Save best first so save_last captures the updated best_value.
        best_path = self.manager.save_best(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics=checkpoint_metrics,
            history=updated_history,
            dataloader_generator=generator,
            capture_rng=True,
        )

        last_path = self.manager.save_last(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics=checkpoint_metrics,
            history=updated_history,
            dataloader_generator=generator,
            capture_rng=True,
        )

        return {
            "best_checkpoint": best_path,
            "last_checkpoint": last_path,
        }

    def resume(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_dataloader: Any,
        checkpoint_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Restore an epoch-boundary checkpoint and return next epoch."""

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch nn.Module.")

        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer.")

        if not hasattr(train_dataloader, "generator"):
            raise VAECheckpointError(
                "Training DataLoader must expose a generator."
            )

        generator = train_dataloader.generator

        if not isinstance(generator, torch.Generator):
            raise VAECheckpointError(
                "Training DataLoader generator is missing or invalid."
            )

        path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else self.checkpoint_dir / "last.pt"
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"VAE checkpoint does not exist: {path}"
            )

        try:
            state = self.manager.load(
                checkpoint_path=path,
                model=model,
                optimizer=optimizer,
                map_location="cpu",
                strict=True,
                restore_rng=True,
                dataloader_generator=generator,
            )
        except Exception as exc:
            raise VAECheckpointError(
                f"Could not resume VAE checkpoint: {path}"
            ) from exc

        history = state.get("history", [])

        if not isinstance(history, list):
            raise VAECheckpointError(
                "Checkpoint history is invalid."
            )

        for entry in history:
            if not isinstance(entry, dict):
                raise VAECheckpointError(
                    "Checkpoint contains an invalid history entry."
                )

        if state["format_version"] < 2:
            raise VAECheckpointError(
                "Exact VAE resume requires checkpoint format version 2."
            )

        if not state["has_rng_state"]:
            raise VAECheckpointError(
                "Exact VAE resume requires saved RNG state."
            )

        if not state["has_dataloader_generator_state"]:
            raise VAECheckpointError(
                "Exact VAE resume requires DataLoader generator state."
            )

        return {
            "completed_epoch": state["epoch"],
            "start_epoch": state["epoch"] + 1,
            "history": history,
            "metrics": state["metrics"],
            "extra_state": state["extra_state"],
            "exact_rng_restored": True,
            "dataloader_state_restored": True,
        }
