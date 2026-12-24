"""Initialization-only orchestration for VAE PACS LODO experiments.

This module wires existing project components together. It deliberately does
not start training, validation epochs, target-domain evaluation, or checkpoint
creation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.generative.vae.checkpointing import VAECheckpointController
from src.generative.vae.dataloader import build_vae_lodo_dataloaders
from src.generative.vae.experiment_config import load_vae_experiment_config
from src.generative.vae.factory import build_vae_components, build_vae_optimizer
from src.generative.vae.preflight import run_vae_gpu_preflight
from src.utils.config import load_project_configs, load_vae_config
from src.utils.experiment import ExperimentRun
from src.utils.reproducibility import (
    capture_reproducibility_metadata,
    configure_reproducibility,
)


class VAERunnerError(RuntimeError):
    """Raised when VAE experiment initialization cannot be completed."""


def initialize_vae_experiment(
    project_root: str | Path,
    *,
    config_path: str | Path | None = None,
    run_name: str | None = None,
    resume_run_id: str | None = None,
) -> dict[str, Any]:
    """Initialize one VAE LODO experiment without training.

    The function configures reproducibility before any intentional CUDA
    initialization, creates an isolated run, verifies CUDA capacity with
    synthetic data, and builds the model, optimizer, and source-only loaders.

    It never calls the VAE training or validation epoch functions.
    """

    root = Path(project_root).resolve()
    if not root.is_dir():
        raise VAERunnerError(f"Project root does not exist: {root}")

    # Configuration reads and validation happen before any experiment side
    # effects or CUDA initialization.
    experiment_config = load_vae_experiment_config(root, config_path)
    project_configs = load_project_configs(root, require_dataset_files=True)
    model_config = load_vae_config(root)

    training = experiment_config["training"]
    optimizer_settings = experiment_config["optimizer"]
    data_settings = experiment_config["data"]
    reproducibility_settings = experiment_config["reproducibility"]

    # Must precede metadata capture, GPU preflight, model placement, and workers.
    reproducibility_state = configure_reproducibility(
        seed=training["seed"],
        deterministic=reproducibility_settings["deterministic"],
        warn_only=reproducibility_settings["warn_only"],
    )

    reproducibility_manifest = capture_reproducibility_metadata(
        seed=training["seed"],
        project_root=root,
        config={
            "experiment": experiment_config,
            "model": model_config,
        },
        experiment_context={
            "experiment_name": experiment_config["experiment"]["name"],
            "held_out_domains": experiment_config["experiment"]["held_out_domains"],
            "initialization_only": True,
        },
        deterministic=reproducibility_settings["deterministic"],
        warn_only=reproducibility_settings["warn_only"],
    )

    run_config = {
        "experiment": experiment_config,
        "model": model_config,
    }
    if resume_run_id is not None:
        if run_name is not None:
            raise VAERunnerError("run_name cannot be combined with resume_run_id.")
        if not isinstance(resume_run_id, str) or not resume_run_id.strip():
            raise VAERunnerError("resume_run_id must be a non-empty run ID.")
        # ExperimentRun.resume only accepts a run explicitly marked interrupted.
        # A stale 'running' run must first be recovered by an operator after
        # independently confirming that its original process has stopped.
        run = ExperimentRun.resume(
            project_root=root,
            experiment_name=experiment_config["experiment"]["name"],
            run_id=resume_run_id,
            config=run_config,
        )
        resumed_existing_run = True
    else:
        run = ExperimentRun.create(
            project_root=root,
            experiment_name=experiment_config["experiment"]["name"],
            run_name=run_name,
            config=run_config,
            reproducibility_manifest=reproducibility_manifest,
        )
        resumed_existing_run = False

    try:
        run.log_event(
            "initialization_started",
            {
                "training_performed": False,
                "target_test_accessed": False,
            },
        )

        # Synthetic CUDA forward/backward/optimizer-step preflight only.
        # This is not PACS training and does not save a checkpoint.
        preflight = run_vae_gpu_preflight(
            root,
            batch_sizes=(1, 2, 4),
            learning_rate=optimizer_settings["learning_rate"],
            weight_decay=optimizer_settings["weight_decay"],
        )
        if preflight.get("status") != "completed":
            raise VAERunnerError(
                "VAE GPU preflight did not complete successfully: "
                f"{preflight.get('status')}"
            )
        if preflight.get("largest_passed_batch_size") is None:
            raise VAERunnerError("No tested VAE batch size passed GPU preflight.")

        model, criterion = build_vae_components(model_config)
        optimizer = build_vae_optimizer(
            model,
            {"optimizer": optimizer_settings},
        )

        pacs = project_configs["pacs"]["dataset"]
        pacs_paths = project_configs["pacs_paths"]
        domains = pacs["domains"]
        classes = pacs["classes"]
        image_size = model_config["model"]["image_size"]

        dataloaders_by_domain = {}
        for held_out_domain in experiment_config["experiment"]["held_out_domains"]:
            dataloaders_by_domain[held_out_domain] = build_vae_lodo_dataloaders(
                held_out_domain=held_out_domain,
                domains=domains,
                classes=classes,
                split_directory=pacs_paths["official_split_directory"],
                image_root=pacs_paths["image_root"],
                dataset_root=pacs_paths["root"],
                batch_size=training["batch_size"],
                seed=training["seed"],
                image_size=image_size,
                num_workers=data_settings["num_workers"],
                pin_memory=data_settings["pin_memory"],
                persistent_workers=data_settings["persistent_workers"],
                prefetch_factor=data_settings["prefetch_factor"],
            )

        # The checkpoint controller is constructed but no checkpoint is saved.
        checkpoint_controller = VAECheckpointController(
            run.path / "checkpoints"
        )

        loader_summary = {
            domain: {
                split: {
                    "samples": len(loader.dataset),
                    "batches": len(loader),
                }
                for split, loader in loaders.items()
            }
            for domain, loaders in dataloaders_by_domain.items()
        }

        initialization_report = {
            "status": "initialized",
            "run_id": run.run_id,
            "resumed_existing_run": resumed_existing_run,
            "run_path": run.relative_path,
            "device_policy": "cuda_required",
            "reproducibility": reproducibility_state,
            "gpu_preflight": preflight,
            "loader_summary": loader_summary,
            "held_out_domains": list(
                experiment_config["experiment"]["held_out_domains"]
            ),
            "training_performed": False,
            "validation_epoch_performed": False,
            "target_test_accessed": False,
            "checkpoint_saved": False,
            "cpu_fallback_used": False,
        }

        run.log_event("initialization_completed", initialization_report)

        return {
            "run": run,
            "model": model,
            "criterion": criterion,
            "optimizer": optimizer,
            "dataloaders": dataloaders_by_domain,
            "checkpoint_controller": checkpoint_controller,
            "preflight": preflight,
            "model_config": model_config,
            "experiment_config": experiment_config,
            "report": initialization_report,
        }

    except Exception as exc:
        try:
            run.log_event(
                "initialization_failed",
                {"error_type": type(exc).__name__, "error": str(exc)},
            )
            run.finalize(
                status="failed",
                summary={
                    "initialization_completed": False,
                    "training_performed": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
        except Exception:
            # Preserve the original initialization failure.
            pass
        raise
