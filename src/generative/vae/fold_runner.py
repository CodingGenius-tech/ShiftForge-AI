"""Independent, sequential training orchestration for PACS VAE LODO folds.

Calling run_vae_lodo_folds performs actual training. Importing this module does not.
Each held-out domain receives a fresh model, criterion, optimizer and checkpoint
directory. Only the supplied source-only train/validation loaders are accepted.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.generative.vae.checkpointing import VAECheckpointController
from src.generative.vae.factory import (
    build_vae_components,
    build_vae_optimizer,
)
from src.generative.vae.trainer import train_vae_one_epoch, validate_vae
from src.utils.reproducibility import configure_reproducibility


class VAEFoldRunnerError(RuntimeError):
    """Raised when independent VAE fold orchestration is invalid."""


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise VAEFoldRunnerError(f"{name} must be a positive integer.")
    return value


def _validate_initialization(initialization: Mapping[str, Any]) -> tuple:
    if not isinstance(initialization, Mapping):
        raise VAEFoldRunnerError("initialization must be a mapping.")

    required = ("dataloaders", "model_config", "experiment_config", "run")
    missing = [key for key in required if key not in initialization]
    if missing:
        raise VAEFoldRunnerError(
            f"Initialization result is missing required fields: {missing}."
        )

    report = initialization.get("report", {})
    if not isinstance(report, Mapping) or report.get("status") != "initialized":
        raise VAEFoldRunnerError("Only a successfully initialized VAE run can train.")
    if report.get("target_test_accessed") is not False:
        raise VAEFoldRunnerError("Initialization report does not confirm target-test isolation.")
    if report.get("training_performed") is not False:
        raise VAEFoldRunnerError("Expected an initialization-only run.")
    preflight = report.get("gpu_preflight")
    if not isinstance(preflight, Mapping) or preflight.get("status") != "completed":
        raise VAEFoldRunnerError("A successful CUDA GPU preflight is required before training.")
    if preflight.get("cpu_fallback_used") is not False:
        raise VAEFoldRunnerError("CPU fallback must remain disabled.")

    dataloaders = initialization["dataloaders"]
    model_config = initialization["model_config"]
    experiment_config = initialization["experiment_config"]
    run = initialization["run"]

    if not isinstance(dataloaders, Mapping):
        raise VAEFoldRunnerError("dataloaders must be a domain-to-splits mapping.")
    if not isinstance(model_config, dict) or not isinstance(experiment_config, dict):
        raise VAEFoldRunnerError("Model and experiment configurations must be dictionaries.")
    if not hasattr(run, "path") or not hasattr(run, "log_event"):
        raise VAEFoldRunnerError("run must be an initialized ExperimentRun.")

    configured_domains = experiment_config.get("experiment", {}).get("held_out_domains")
    if not isinstance(configured_domains, list) or not configured_domains:
        raise VAEFoldRunnerError("Four configured held-out domains are required.")
    if len(configured_domains) != 4 or len(set(configured_domains)) != 4:
        raise VAEFoldRunnerError("Exactly four unique PACS held-out domains are required.")
    if set(dataloaders) != set(configured_domains):
        raise VAEFoldRunnerError("DataLoader domains do not match configured LODO domains.")

    for domain in configured_domains:
        splits = dataloaders[domain]
        if not isinstance(splits, Mapping) or set(splits) != {"train", "validation"}:
            raise VAEFoldRunnerError(
                f"{domain} must contain exactly train and validation loaders; "
                "target-test loaders are prohibited."
            )
        for split_name in ("train", "validation"):
            if not isinstance(splits[split_name], DataLoader):
                raise VAEFoldRunnerError(
                    f"{domain}.{split_name} must be a PyTorch DataLoader."
                )

    training = experiment_config.get("training")
    if not isinstance(training, dict):
        raise VAEFoldRunnerError("training configuration is required.")
    epochs = _positive_int(training.get("epochs"), "training.epochs")
    seed = training.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise VAEFoldRunnerError("training.seed must be a non-negative integer.")

    clip = training.get("gradient_clip_norm")
    if clip is not None and (
        isinstance(clip, bool)
        or not isinstance(clip, (int, float))
        or not math.isfinite(float(clip))
        or clip <= 0
    ):
        raise VAEFoldRunnerError("gradient_clip_norm must be positive or None.")

    reproducibility = experiment_config.get("reproducibility")
    if not isinstance(reproducibility, dict):
        raise VAEFoldRunnerError("reproducibility configuration is required.")

    return configured_domains, dataloaders, model_config, experiment_config, run, epochs, seed, clip


def run_vae_lodo_folds(
    initialization: Mapping[str, Any],
    *,
    device: torch.device | str | None = None,
    max_epochs: int | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Train four independent folds sequentially.

    This is the explicit training entry point. Do not call it during
    initialization-only checks. `max_epochs` is a bounded execution control
    useful for controlled pilots; it never changes the saved full protocol.
    """
    (
        domains,
        dataloaders_by_domain,
        model_config,
        experiment_config,
        run,
        configured_epochs,
        seed,
        gradient_clip_norm,
    ) = _validate_initialization(initialization)

    if not isinstance(resume, bool):
        raise VAEFoldRunnerError("resume must be a boolean.")
    # max_epochs is a per-invocation cap for EACH fold. On resume, it advances
    # from that fold's checkpoint rather than acting as an absolute epoch limit.
    epochs_per_invocation = (
        configured_epochs
        if max_epochs is None
        else _positive_int(max_epochs, "max_epochs")
    )
    if epochs_per_invocation > configured_epochs:
        raise VAEFoldRunnerError(
            "max_epochs cannot exceed configured training.epochs."
        )

    reproducibility = experiment_config["reproducibility"]
    optimizer_config = {"optimizer": experiment_config["optimizer"]}
    fold_results: dict[str, Any] = {}

    run.log_event(
        "vae_lodo_training_started",
        {
            "domains": list(domains),
            "max_epochs_per_fold_this_invocation": epochs_per_invocation,
            "configured_epochs": configured_epochs,
            "resume_enabled": resume,
            "target_test_accessed": False,
        },
    )

    for fold_index, held_out_domain in enumerate(domains):
        # Reset each fold to the declared seed. Objects and checkpoint paths
        # are nevertheless newly created for every fold.
        configure_reproducibility(
            seed=seed,
            deterministic=reproducibility["deterministic"],
            warn_only=reproducibility["warn_only"],
        )

        model, criterion = build_vae_components(model_config)
        optimizer = build_vae_optimizer(model, optimizer_config)

        fold_directory = Path(run.path) / held_out_domain
        checkpoint_directory = fold_directory / "checkpoints"
        checkpoint_controller = VAECheckpointController(checkpoint_directory)
        train_loader = dataloaders_by_domain[held_out_domain]["train"]
        validation_loader = dataloaders_by_domain[held_out_domain]["validation"]

        history: list[dict[str, Any]] = []
        start_epoch = 1
        resumed = False
        last_checkpoint = checkpoint_directory / "last.pt"
        best_checkpoint = checkpoint_directory / "best.pt"

        if not resume and (last_checkpoint.exists() or best_checkpoint.exists()):
            raise VAEFoldRunnerError(
                f"{held_out_domain} already has checkpoints. Use resume=True "
                "or create a new experiment run directory."
            )
        if resume and best_checkpoint.exists() and not last_checkpoint.exists():
            raise VAEFoldRunnerError(
                f"{held_out_domain} has a best checkpoint but no last checkpoint; "
                "refusing an unsafe fresh start."
            )

        if resume and last_checkpoint.is_file():
            state = checkpoint_controller.resume(
                model=model,
                optimizer=optimizer,
                train_dataloader=train_loader,
            )
            start_epoch = state["start_epoch"]
            history = state["history"]
            resumed = True
            if start_epoch < 1 or start_epoch > configured_epochs + 1:
                raise VAEFoldRunnerError(
                    f"{held_out_domain} checkpoint epoch is outside the configured schedule."
                )

        # Determine this invocation's final epoch before recording the event.
        # This also handles already-completed folds where start_epoch is
        # configured_epochs + 1 and the training loop is intentionally empty.
        fold_history = list(history)
        final_epoch = min(
            configured_epochs,
            start_epoch + epochs_per_invocation - 1,
        )

        run.log_event(
            "vae_lodo_fold_started",
            {
                "held_out_domain": held_out_domain,
                "fold_index": fold_index,
                "start_epoch": start_epoch,
                "end_epoch": final_epoch,
                "resumed": resumed,
                "checkpoint_directory": str(fold_directory / "checkpoints"),
                "target_test_accessed": False,
            },
        )

        for epoch in range(start_epoch, final_epoch + 1):
            train_metrics = train_vae_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device=device,
                gradient_clip_norm=gradient_clip_norm,
            )
            validation_metrics = validate_vae(
                model,
                validation_loader,
                criterion,
                device=device,
            )
            checkpoint_paths = checkpoint_controller.save_epoch(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                history=fold_history,
                train_dataloader=train_loader,
            )
            # Keep the exact flat history schema expected by
            # VAECheckpointController so subsequent saves and resume remain
            # consistent across every epoch.
            fold_history.append(
                {
                    "epoch": epoch,
                    "train_total_loss": float(train_metrics["total_loss"]),
                    "train_reconstruction_loss": float(
                        train_metrics["reconstruction_loss"]
                    ),
                    "train_kl_loss": float(train_metrics["kl_loss"]),
                    "validation_total_loss": float(validation_metrics["total_loss"]),
                    "validation_reconstruction_loss": float(
                        validation_metrics["reconstruction_loss"]
                    ),
                    "validation_kl_loss": float(validation_metrics["kl_loss"]),
                    "train_samples": int(train_metrics["samples"]),
                    "validation_samples": int(validation_metrics["samples"]),
                    "train_batches": int(train_metrics["batches"]),
                    "validation_batches": int(validation_metrics["batches"]),
                }
            )

            run.log_metrics(
                {
                    f"{held_out_domain}/train_total_loss": float(train_metrics["total_loss"]),
                    f"{held_out_domain}/validation_total_loss": float(
                        validation_metrics["total_loss"]
                    ),
                    f"{held_out_domain}/train_reconstruction_loss": float(
                        train_metrics["reconstruction_loss"]
                    ),
                    f"{held_out_domain}/validation_reconstruction_loss": float(
                        validation_metrics["reconstruction_loss"]
                    ),
                    f"{held_out_domain}/train_kl_loss": float(train_metrics["kl_loss"]),
                    f"{held_out_domain}/validation_kl_loss": float(
                        validation_metrics["kl_loss"]
                    ),
                },
                step=epoch,
            )

        fold_status = (
            "completed"
            if start_epoch > configured_epochs or final_epoch >= configured_epochs
            else "partial"
        )
        result = {
            "held_out_domain": held_out_domain,
            "status": fold_status,
            "start_epoch": start_epoch,
            "completed_epoch": min(configured_epochs, max(start_epoch - 1, final_epoch)),
            "history": fold_history,
            "checkpoint_directory": str(checkpoint_controller.checkpoint_dir),
            "last_checkpoint": str(last_checkpoint) if last_checkpoint.is_file() else None,
            "best_checkpoint": (
                str(checkpoint_controller.checkpoint_dir / "best.pt")
                if (checkpoint_controller.checkpoint_dir / "best.pt").is_file()
                else None
            ),
            "resumed": resumed,
            "target_test_accessed": False,
        }
        fold_results[held_out_domain] = result
        run.log_event("vae_lodo_fold_finished", result)

        # Release fold-specific GPU allocations before constructing the next
        # model. Emptying the CUDA cache is not a CPU fallback.
        del model, criterion, optimizer, checkpoint_controller
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_complete = all(item["status"] == "completed" for item in fold_results.values())
    summary = {
        "status": "completed" if all_complete else "partial",
        "folds": fold_results,
        "training_performed": any(
            len(result["history"]) > 0 for result in fold_results.values()
        ),
        "target_test_accessed": False,
        "cpu_fallback_used": False,
    }
    run.log_event("vae_lodo_training_finished", summary)
    # A partial, intentionally capped invocation is persisted as interrupted so
    # ExperimentRun.resume can reopen it after the operator chooses to continue.
    # A full four-fold run is finalized as completed.
    run.finalize(
        status="completed" if all_complete else "interrupted",
        summary=summary,
    )
    return summary
