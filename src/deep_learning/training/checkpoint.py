"""Safe, atomic checkpoint management for ShiftForge AI."""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Mapping

import torch
import torch.nn as nn

from src.utils.reproducibility import capture_rng_state, restore_rng_state

CHECKPOINT_FORMAT_VERSION = 2
SUPPORTED_CHECKPOINT_VERSIONS = {1, 2}


class CheckpointError(RuntimeError):
    """Raised when checkpoint operations fail."""


class CheckpointManager:
    """Save, load, and track best/last checkpoints.

    Version 2 adds epoch-boundary resume state. Version 1 checkpoints remain
    loadable, but cannot provide exact RNG/history restoration.
    """

    def __init__(self, checkpoint_dir, best_metric: str = "loss", mode: str = "min"):
        if not isinstance(best_metric, str) or not best_metric.strip():
            raise ValueError("best_metric must be a non-empty string.")
        if mode not in ("min", "max"):
            raise ValueError("mode must be either 'min' or 'max'.")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.best_metric = best_metric
        self.mode = mode
        self.best_value: Optional[float] = None

    def _is_better(self, value: float) -> bool:
        if self.best_value is None:
            return True
        return value < self.best_value if self.mode == "min" else value > self.best_value

    @staticmethod
    def _validate_epoch(epoch: int) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError("epoch must be an integer.")
        if epoch < 0:
            raise ValueError("epoch cannot be negative.")

    @staticmethod
    def _validate_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
        if not isinstance(metrics, dict):
            raise TypeError("metrics must be a dictionary.")
        validated = {}
        for key, value in metrics.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Metric names must be non-empty strings.")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"Metric '{key}' must be numeric.")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"Metric '{key}' must be finite.")
            validated[key] = value
        return validated

    def _atomic_save(self, payload: dict, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent,
                prefix=f".{destination.name}.", suffix=".tmp", delete=False
            ) as handle:
                temporary_path = Path(handle.name)
                torch.save(payload, handle)
            os.replace(temporary_path, destination)
        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _validate_history(history):
        if history is None:
            return []
        if not isinstance(history, list):
            raise TypeError("history must be a list.")
        # Round-trip through JSON enforces primitive, portable history values.
        import json
        try:
            clean = json.loads(json.dumps(history, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("history must contain JSON-safe finite values.") from exc
        if not all(isinstance(item, dict) for item in clean):
            raise ValueError("Each history entry must be a dictionary.")
        return clean

    def _build_payload(
        self, model, optimizer, epoch, metrics, *,
        scheduler=None, history=None, dataloader_generator=None,
        extra_state: Mapping[str, Any] | None = None,
        capture_rng: bool = True,
    ):
        self._validate_epoch(epoch)
        validated_metrics = self._validate_metrics(metrics)
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch nn.Module.")
        if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer or None.")
        if scheduler is not None and not hasattr(scheduler, "state_dict"):
            raise TypeError("scheduler must provide state_dict().")
        generator_state = None
        if dataloader_generator is not None:
            if not isinstance(dataloader_generator, torch.Generator):
                raise TypeError("dataloader_generator must be torch.Generator or None.")
            generator_state = dataloader_generator.get_state()
        return {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "metrics": validated_metrics,
            "rng_state": capture_rng_state() if capture_rng else None,
            "dataloader_generator_state": generator_state,
            "history": self._validate_history(history),
            "extra_state": dict(extra_state or {}),
            "best_value": self.best_value,
        }

    def save_last(
        self, model, optimizer, epoch, metrics, *,
        scheduler=None, history=None, dataloader_generator=None,
        extra_state=None, capture_rng: bool = True,
    ) -> Path:
        payload = self._build_payload(
            model, optimizer, epoch, metrics, scheduler=scheduler,
            history=history, dataloader_generator=dataloader_generator,
            extra_state=extra_state, capture_rng=capture_rng,
        )
        candidate = payload["metrics"].get(self.best_metric)
        if candidate is not None and self._is_better(candidate):
            payload["best_value"] = candidate
        destination = self.checkpoint_dir / "last.pt"
        self._atomic_save(payload, destination)
        return destination

    def save_best(
        self, model, optimizer, epoch, metrics, *,
        scheduler=None, history=None, dataloader_generator=None,
        extra_state=None, capture_rng: bool = True,
    ) -> Optional[Path]:
        validated = self._validate_metrics(metrics)
        if self.best_metric not in validated:
            raise ValueError(f"Required best metric '{self.best_metric}' is missing.")
        candidate = validated[self.best_metric]
        if not self._is_better(candidate):
            return None
        payload = self._build_payload(
            model, optimizer, epoch, validated, scheduler=scheduler,
            history=history, dataloader_generator=dataloader_generator,
            extra_state=extra_state, capture_rng=capture_rng,
        )
        payload["best_value"] = candidate
        destination = self.checkpoint_dir / "best.pt"
        self._atomic_save(payload, destination)
        # Update in-memory selection state only after atomic save succeeds.
        self.best_value = candidate
        return destination

    def load(
        self, checkpoint_path, model, optimizer=None, map_location="cpu",
        strict=True, *, scheduler=None, restore_rng: bool = False,
        dataloader_generator=None,
    ) -> dict:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch nn.Module.")
        if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer or None.")
        if not isinstance(strict, bool) or not isinstance(restore_rng, bool):
            raise TypeError("strict and restore_rng must be booleans.")
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        try:
            payload = torch.load(path, map_location=map_location, weights_only=True)
        except Exception as exc:
            raise CheckpointError(f"Could not safely load checkpoint: {path}") from exc

        required = {"format_version", "epoch", "model_state_dict",
                    "optimizer_state_dict", "metrics"}
        if not isinstance(payload, dict) or not required.issubset(payload):
            raise CheckpointError("Checkpoint structure is invalid.")
        version = payload["format_version"]
        if version not in SUPPORTED_CHECKPOINT_VERSIONS:
            raise CheckpointError("Unsupported checkpoint format version.")
        self._validate_epoch(payload["epoch"])
        metrics = self._validate_metrics(payload["metrics"])
        if not isinstance(payload["model_state_dict"], dict):
            raise CheckpointError("Model state dictionary is invalid.")
        if optimizer is not None and payload["optimizer_state_dict"] is None:
            raise CheckpointError("Checkpoint does not contain optimizer state.")
        if scheduler is not None and payload.get("scheduler_state_dict") is None:
            raise CheckpointError("Checkpoint does not contain scheduler state.")

        model.load_state_dict(payload["model_state_dict"], strict=strict)
        if optimizer is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])

        if dataloader_generator is not None:
            generator_state = payload.get("dataloader_generator_state")
            if generator_state is None:
                raise CheckpointError("Checkpoint does not contain DataLoader generator state.")
            dataloader_generator.set_state(generator_state.cpu())

        saved_best = payload.get("best_value")
        if saved_best is not None:
            if isinstance(saved_best, bool) or not isinstance(saved_best, (int, float)) or not math.isfinite(float(saved_best)):
                raise CheckpointError("Checkpoint best-metric state is invalid.")
            self.best_value = float(saved_best)
        elif self.best_metric in metrics:
            # Legacy v1 fallback: the checkpoint metric is the only available
            # selection reference; exact best-so-far state cannot be recovered.
            candidate = metrics[self.best_metric]
            if self.best_value is None or self._is_better(candidate):
                self.best_value = candidate

        if restore_rng:
            rng_state = payload.get("rng_state")
            if rng_state is None:
                raise CheckpointError(
                    "This checkpoint has no RNG state; exact resume is unavailable."
                )
            try:
                restore_rng_state(rng_state)
            except Exception as exc:
                raise CheckpointError("Could not restore checkpoint RNG state.") from exc

        return {
            "epoch": payload["epoch"],
            "metrics": metrics,
            "format_version": version,
            "history": payload.get("history", []),
            "extra_state": payload.get("extra_state", {}),
            "has_rng_state": payload.get("rng_state") is not None,
            "has_dataloader_generator_state": payload.get("dataloader_generator_state") is not None,
        }
