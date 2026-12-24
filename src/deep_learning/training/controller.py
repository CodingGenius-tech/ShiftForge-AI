"""Epoch-level training orchestration for ShiftForge AI."""
from __future__ import annotations

from typing import Any
import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.deep_learning.training.checkpoint import CheckpointManager, CheckpointError
from src.deep_learning.training.engine import (
    evaluate, train_one_epoch, resolve_cuda_device,
)
from src.deep_learning.training.training_config import TrainingConfig
from src.utils.experiment import ExperimentRun


class TrainingControllerError(RuntimeError):
    """Raised when the training controller cannot complete its workflow."""


class TrainingController:
    """Coordinate training, source validation, logging, and resumable checkpoints.

    The controller deliberately accepts only training and validation loaders.
    A held-out target-test loader is never accepted or evaluated here.
    Resume is supported at completed epoch boundaries. Exact replay is scoped
    to num_workers=0 because worker/prefetch RNG queues are not checkpointed.
    """

    def __init__(
        self, *, model: nn.Module, optimizer: torch.optim.Optimizer,
        criterion: nn.Module, config: TrainingConfig, experiment: ExperimentRun,
        checkpoint_manager: CheckpointManager,
        device: str | torch.device | None = None, scheduler=None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TrainingControllerError("model must be a torch.nn.Module.")
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TrainingControllerError("optimizer must be a PyTorch optimizer.")
        if not isinstance(criterion, nn.Module):
            raise TrainingControllerError("criterion must be a torch.nn.Module.")
        if not isinstance(config, TrainingConfig):
            raise TrainingControllerError("config must be a TrainingConfig.")
        if not isinstance(experiment, ExperimentRun):
            raise TrainingControllerError("experiment must be an ExperimentRun.")
        if not isinstance(checkpoint_manager, CheckpointManager):
            raise TrainingControllerError("checkpoint_manager must be a CheckpointManager.")
        if checkpoint_manager.best_metric != "loss" or checkpoint_manager.mode != "min":
            raise TrainingControllerError(
                "TrainingController requires best_metric='loss' and mode='min'."
            )
        if scheduler is not None and not hasattr(scheduler, "state_dict"):
            raise TrainingControllerError("scheduler must provide state_dict().")
        self.model, self.optimizer, self.criterion = model, optimizer, criterion
        self.config, self.experiment = config, experiment
        self.checkpoint_manager = checkpoint_manager
        try:
            self.device = resolve_cuda_device(device)
        except Exception as exc:
            raise TrainingControllerError(str(exc)) from exc
        self.scheduler = scheduler

    @staticmethod
    def _validate_loader(loader: DataLoader, name: str) -> None:
        if not isinstance(loader, DataLoader):
            raise TrainingControllerError(f"{name} must be a DataLoader.")
        if len(loader) == 0:
            raise TrainingControllerError(f"{name} must not be empty.")

    def _resolve_device_description(self) -> str:
        if self.device is not None:
            return str(self.device)
        parameter = next(self.model.parameters(), None)
        if parameter is not None:
            return str(parameter.device)
        buffer = next(self.model.buffers(), None)
        return str(buffer.device) if buffer is not None else str(self.device)

    @staticmethod
    def _generator(loader):
        generator = getattr(loader, "generator", None)
        return generator if isinstance(generator, torch.Generator) else None

    def fit(
        self, train_loader: DataLoader, validation_loader: DataLoader, *,
        resume_from: str | None = None,
    ) -> dict[str, Any]:
        """Train to config.epochs, or continue an interrupted run from last.pt."""
        history: list[dict[str, Any]] = []
        start_epoch = 0
        best_validation_loss = self.checkpoint_manager.best_value
        train_generator = self._generator(train_loader)

        try:
            self._validate_loader(train_loader, "train_loader")
            self._validate_loader(validation_loader, "validation_loader")
            if self.config.num_workers != 0 or train_loader.num_workers != 0 or validation_loader.num_workers != 0:
                if resume_from is not None:
                    raise TrainingControllerError(
                        "Exact resume currently requires config.num_workers=0 and both loaders num_workers=0."
                    )

            # Move the model to its training device BEFORE restoring optimizer
            # state. PyTorch maps optimizer state tensors to the device of the
            # associated parameters during load_state_dict(); loading while the
            # model is still on CPU would leave momentum buffers on CPU, then
            # train_one_epoch() would move only the model to CUDA.
            # CUDA was validated and initialized during controller construction.
            # Move both model and criterion before restoring optimizer state.
            self.model.to(self.device)
            self.criterion.to(self.device)
            if any(p.device != self.device for p in self.model.parameters()):
                raise TrainingControllerError(
                    "All model parameters must reside on the selected CUDA device."
                )

            if resume_from is not None:
                loaded = self.checkpoint_manager.load(
                    resume_from, self.model, self.optimizer,
                    scheduler=self.scheduler, restore_rng=True,
                    dataloader_generator=train_generator,
                )
                if loaded["format_version"] < 2 or not loaded["has_rng_state"]:
                    raise TrainingControllerError(
                        "Checkpoint predates resumable format v2; exact resume is unavailable."
                    )
                history = loaded["history"]
                start_epoch = loaded["epoch"] + 1
                best_validation_loss = self.checkpoint_manager.best_value
                if start_epoch > self.config.epochs:
                    raise TrainingControllerError(
                        "Checkpoint epoch is beyond configured total epochs."
                    )
                # A resumed run's metric log may contain an uncommitted tail if
                # the process stopped between logging and atomic checkpointing.
                self._reconcile_metric_log(start_epoch)

            self.experiment.log_event(
                "training_started" if resume_from is None else "training_resumed",
                {
                    "epochs": self.config.epochs,
                    "start_epoch": start_epoch,
                    "best_checkpoint_metric": "source_validation_loss",
                    "device": self._resolve_device_description(),
                    "resume_from": str(resume_from) if resume_from else None,
                },
            )

            for epoch in range(start_epoch, self.config.epochs):
                train_metrics = train_one_epoch(
                    model=self.model, dataloader=train_loader,
                    criterion=self.criterion, optimizer=self.optimizer,
                    device=self.device, gradient_clip_norm=self.config.gradient_clip_norm,
                )
                validation_metrics = evaluate(
                    model=self.model, dataloader=validation_loader,
                    criterion=self.criterion, device=self.device,
                )
                record: dict[str, Any] = {
                    "epoch": epoch,
                    "train_loss": float(train_metrics["loss"]),
                    "train_accuracy": float(train_metrics["accuracy"]),
                    "train_samples": int(train_metrics["samples"]),
                    "validation_loss": float(validation_metrics["loss"]),
                    "validation_accuracy": float(validation_metrics["accuracy"]),
                    "validation_samples": int(validation_metrics["samples"]),
                }
                checkpoint_metrics = {
                    "loss": record["validation_loss"],
                    "accuracy": record["validation_accuracy"],
                    "train_loss": record["train_loss"],
                    "train_accuracy": record["train_accuracy"],
                    "validation_loss": record["validation_loss"],
                    "validation_accuracy": record["validation_accuracy"],
                }
                improved = (
                    best_validation_loss is None
                    or record["validation_loss"] < best_validation_loss
                )
                record["best_checkpoint_updated"] = int(improved)
                candidate_history = history + [record]

                # Step scheduler at the epoch boundary before checkpointing,
                # so the saved scheduler state is the state for the next epoch.
                if self.scheduler is not None:
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(record["validation_loss"])
                    else:
                        self.scheduler.step()

                self.experiment.log_metrics(
                    {k: v for k, v in record.items() if k != "epoch"}, step=epoch
                )
                self.checkpoint_manager.save_last(
                    self.model, self.optimizer, epoch, checkpoint_metrics,
                    scheduler=self.scheduler, history=candidate_history,
                    dataloader_generator=train_generator,
                )
                best_path = self.checkpoint_manager.save_best(
                    self.model, self.optimizer, epoch, checkpoint_metrics,
                    scheduler=self.scheduler, history=candidate_history,
                    dataloader_generator=train_generator,
                )
                # save_best can reject based on its restored best_value; use its
                # result as the authoritative update indicator.
                improved = best_path is not None
                record["best_checkpoint_updated"] = int(improved)
                if improved:
                    best_validation_loss = record["validation_loss"]
                history.append(record)
                self.experiment.log_event(
                    "epoch_completed",
                    {
                        "epoch": epoch, "train_loss": record["train_loss"],
                        "validation_loss": record["validation_loss"],
                        "best_checkpoint_updated": improved,
                    },
                )

            if not history:
                raise TrainingControllerError("No epochs remain to train.")
            summary = {
                "status": "completed",
                "epochs_completed": len(history),
                "total_epochs": self.config.epochs,
                "best_validation_loss": best_validation_loss,
                "final_train_loss": history[-1]["train_loss"],
                "final_validation_loss": history[-1]["validation_loss"],
                "final_validation_accuracy": history[-1]["validation_accuracy"],
            }
            self.experiment.log_event("training_completed", summary)
            self.experiment.finalize("completed", summary)
            return {**summary, "history": history}

        except KeyboardInterrupt:
            # Preserve the last atomically completed epoch for later recovery.
            try:
                self.experiment.log_event(
                    "training_interrupted", {"epochs_in_this_session": len(history)}
                )
                self.experiment.finalize(
                    "interrupted", {"epochs_in_this_session": len(history)}
                )
            except Exception:
                pass
            raise
        except Exception as exc:
            try:
                self.experiment.log_event(
                    "training_failed",
                    {"error_type": type(exc).__name__, "error": str(exc),
                     "epochs_in_this_session": len(history)},
                )
                self.experiment.finalize(
                    "failed",
                    {"epochs_in_this_session": len(history),
                     "error_type": type(exc).__name__, "error": str(exc)},
                )
            except Exception:
                pass
            raise TrainingControllerError(
                f"Training failed after {len(history)} epoch(s) in this session."
            ) from exc

    def _reconcile_metric_log(self, next_epoch: int) -> None:
        """Drop metric records at/after next_epoch that lack a committed checkpoint."""
        path = self.experiment.path / "logs" / "metrics.jsonl"
        if not path.exists():
            return
        kept = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = item.get("step")
            if not isinstance(step, int) or step < next_epoch:
                kept.append(json.dumps(item, sort_keys=True, allow_nan=False))
        temporary = path.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        temporary.replace(path)
