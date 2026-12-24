"""Leakage-aware, CUDA-only evaluation for trained PACS VAE LODO checkpoints.

This module evaluates each held-out domain only after the corresponding fold has
finished training. It never changes training checkpoints and never uses target
metrics for model selection.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image

from src.data.pacs_dataset import PACSImageDataset, read_official_split
from src.generative.vae.factory import build_vae_components
from src.utils.config import load_project_configs, load_vae_config
from src.generative.vae.experiment_config import load_vae_experiment_config


class VAEEvaluationError(RuntimeError):
    """Raised when post-training VAE evaluation cannot be completed."""


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id.strip():
        raise VAEEvaluationError("run_id must be a non-empty string.")
    if run_id in {".", ".."} or "/" in run_id or "\\" in run_id:
        raise VAEEvaluationError("run_id must be a single directory name.")
    return run_id


def _resolve_cuda_device(device: torch.device | str | None) -> torch.device:
    if not torch.cuda.is_available():
        raise VAEEvaluationError(
            "CUDA is unavailable. VAE evaluation is CUDA-only; CPU fallback is prohibited."
        )
    resolved = torch.device("cuda" if device is None else device)
    if resolved.type != "cuda":
        raise VAEEvaluationError("VAE evaluation requires a CUDA device.")
    try:
        torch.cuda.get_device_properties(resolved)
    except Exception as exc:
        raise VAEEvaluationError(f"Requested CUDA device is unavailable: {resolved}") from exc
    return resolved


def _load_best_checkpoint(path: Path) -> tuple[dict[str, Any], int]:
    if not path.is_file():
        raise FileNotFoundError(f"Best VAE checkpoint not found: {path}")
    try:
        # CPU deserialization is used only for checkpoint I/O. Model inference
        # remains on CUDA; state tensors are copied into the CUDA model below.
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise VAEEvaluationError(f"Could not read checkpoint: {path}") from exc
    if not isinstance(state, dict) or not isinstance(state.get("model_state_dict"), dict):
        raise VAEEvaluationError(f"Checkpoint has no valid model_state_dict: {path}")
    epoch = state.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
        raise VAEEvaluationError(f"Checkpoint has an invalid epoch: {path}")
    return state, epoch


def _batch_metrics(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return per-image pixel metrics; tensors must remain on CUDA."""
    if not target.is_cuda or not reconstruction.is_cuda:
        raise VAEEvaluationError("Metric computation requires CUDA tensors.")
    if target.shape != reconstruction.shape or target.ndim != 4:
        raise VAEEvaluationError("Target and reconstruction must have matching BCHW shapes.")
    if not torch.isfinite(target).all() or not torch.isfinite(reconstruction).all():
        raise VAEEvaluationError("Target or reconstruction contains non-finite values.")
    difference = reconstruction - target
    mse = difference.square().flatten(1).mean(dim=1)
    mae = difference.abs().flatten(1).mean(dim=1)
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-12))
    return {"mse": mse, "mae": mae, "psnr_db": psnr}


def _aggregate_metric_sums(
    sums: dict[str, float],
    sample_count: int,
) -> dict[str, float]:
    if sample_count <= 0:
        raise VAEEvaluationError("Cannot aggregate an empty evaluation split.")
    return {name: value / sample_count for name, value in sums.items()}


def _save_grid(tensor: torch.Tensor, path: Path, nrow: int) -> None:
    if not tensor.is_cuda:
        raise VAEEvaluationError("Image generation must complete on CUDA.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Moving generated pixels to CPU is for file serialization only.
    save_image(tensor.detach().to(device="cpu"), path, nrow=nrow)


def evaluate_vae_lodo_checkpoints(
    project_root: str | Path,
    run_id: str,
    *,
    batch_size: int = 4,
    num_prior_samples: int = 16,
    device: torch.device | str | None = None,
    output_directory: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate best checkpoints on their held-out PACS test domains.

    Target-test data is opened only here, after the training run is completed.
    It is used exclusively for reporting; it must not influence checkpoint
    selection, tuning, augmentation selection, or feedback decisions.
    """
    run_id = _validate_run_id(run_id)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise VAEEvaluationError("batch_size must be a positive integer.")
    if (
        isinstance(num_prior_samples, bool)
        or not isinstance(num_prior_samples, int)
        or num_prior_samples <= 0
    ):
        raise VAEEvaluationError("num_prior_samples must be a positive integer.")

    root = Path(project_root).resolve()
    if not root.is_dir():
        raise VAEEvaluationError(f"Project root does not exist: {root}")

    run_directory = (root / "outputs" / "experiments" / "vae-pacs-lodo" / run_id).resolve()
    expected_parent = (root / "outputs" / "experiments" / "vae-pacs-lodo").resolve()
    if expected_parent not in run_directory.parents:
        raise VAEEvaluationError("Resolved run directory escapes the experiment directory.")
    if not run_directory.is_dir():
        raise FileNotFoundError(f"Training run directory not found: {run_directory}")

    metadata_path = run_directory / "run_metadata.json"
    if not metadata_path.is_file():
        raise VAEEvaluationError("Training run metadata is missing.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "completed":
        raise VAEEvaluationError(
            "Target-test evaluation is permitted only for a completed training run."
        )

    experiment_config = load_vae_experiment_config(root)
    model_config = load_vae_config(root)
    project_config = load_project_configs(root, require_dataset_files=True)
    domains = experiment_config["experiment"]["held_out_domains"]
    pacs = project_config["pacs"]["dataset"]
    paths = project_config["pacs_paths"]
    resolved_device = _resolve_cuda_device(device)

    if output_directory is None:
        output_root = (
            root / "outputs" / "evaluations" / "vae-pacs-lodo" / run_id
        ).resolve()
    else:
        candidate = Path(output_directory)
        if not candidate.is_absolute():
            candidate = root / candidate
        output_root = candidate.resolve()
    try:
        output_root.relative_to(root)
    except ValueError as exc:
        raise VAEEvaluationError(
            "Evaluation output must remain inside the ShiftForge project root."
        ) from exc
    if (output_root / "evaluation_summary.json").exists():
        raise VAEEvaluationError(
            f"Evaluation summary already exists; refusing to overwrite: {output_root}"
        )
    output_root.mkdir(parents=True, exist_ok=True)

    image_size = model_config["model"]["image_size"]
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    fold_results: dict[str, Any] = {}
    for fold_index, held_out_domain in enumerate(domains):
        checkpoint_path = (
            run_directory / held_out_domain / "checkpoints" / "best.pt"
        )
        checkpoint_state, checkpoint_epoch = _load_best_checkpoint(checkpoint_path)

        target_records = read_official_split(
            domain=held_out_domain,
            split="test",
            split_directory=paths["official_split_directory"],
            image_root=paths["image_root"],
            dataset_root=paths["root"],
            classes=pacs["classes"],
        )
        target_dataset = PACSImageDataset(
            target_records,
            transform=eval_transform,
            return_metadata=False,
        )
        generator = torch.Generator()
        generator.manual_seed(experiment_config["training"]["seed"] + 1000 + fold_index)
        target_loader = DataLoader(
            target_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            drop_last=False,
            generator=generator,
        )

        model, _ = build_vae_components(model_config)
        model = model.to(resolved_device)
        try:
            model.load_state_dict(checkpoint_state["model_state_dict"], strict=True)
        except Exception as exc:
            raise VAEEvaluationError(
                f"Checkpoint/model architecture mismatch for {held_out_domain}."
            ) from exc
        model.eval()

        metric_sums = {
            "posterior_mean_mse": 0.0,
            "posterior_mean_mae": 0.0,
            "posterior_mean_psnr_db": 0.0,
            "sampled_mse": 0.0,
            "sampled_mae": 0.0,
            "sampled_psnr_db": 0.0,
            "kl_divergence": 0.0,
        }
        evaluated_samples = 0
        preview_originals = None
        preview_mean_reconstructions = None
        preview_sampled_reconstructions = None

        # A dedicated CUDA generator makes sampled reconstructions and prior
        # samples repeatable without changing the training RNG/checkpoints.
        cuda_generator = torch.Generator(device=resolved_device)
        cuda_generator.manual_seed(experiment_config["training"]["seed"] + 2000 + fold_index)

        with torch.inference_mode():
            for images, _labels in target_loader:
                images = images.to(resolved_device, non_blocking=True)
                if not torch.isfinite(images).all():
                    raise VAEEvaluationError(
                        f"Non-finite target image encountered in {held_out_domain}."
                    )
                if images.min().item() < 0.0 or images.max().item() > 1.0:
                    raise VAEEvaluationError(
                        f"Target image range is outside [0, 1] in {held_out_domain}."
                    )

                mu, logvar = model.encoder(images)
                posterior_mean = model.decoder(mu)
                epsilon = torch.randn(
                    logvar.shape,
                    dtype=logvar.dtype,
                    device=resolved_device,
                    generator=cuda_generator,
                )
                latent_sample = mu + epsilon * torch.exp(0.5 * logvar)
                sampled_reconstruction = model.decoder(latent_sample)

                mean_metrics = _batch_metrics(images, posterior_mean)
                sampled_metrics = _batch_metrics(images, sampled_reconstruction)
                kl_per_image = -0.5 * (
                    1.0 + logvar - mu.square() - logvar.exp()
                ).sum(dim=1)

                batch_count = images.shape[0]
                evaluated_samples += batch_count
                metric_sums["posterior_mean_mse"] += mean_metrics["mse"].sum().item()
                metric_sums["posterior_mean_mae"] += mean_metrics["mae"].sum().item()
                metric_sums["posterior_mean_psnr_db"] += mean_metrics["psnr_db"].sum().item()
                metric_sums["sampled_mse"] += sampled_metrics["mse"].sum().item()
                metric_sums["sampled_mae"] += sampled_metrics["mae"].sum().item()
                metric_sums["sampled_psnr_db"] += sampled_metrics["psnr_db"].sum().item()
                metric_sums["kl_divergence"] += kl_per_image.sum().item()

                if preview_originals is None:
                    preview_count = min(8, batch_count)
                    preview_originals = images[:preview_count].detach()
                    preview_mean_reconstructions = posterior_mean[:preview_count].detach()
                    preview_sampled_reconstructions = sampled_reconstruction[:preview_count].detach()

        if evaluated_samples != len(target_dataset):
            raise VAEEvaluationError(
                f"Evaluated sample count mismatch for {held_out_domain}: "
                f"{evaluated_samples} != {len(target_dataset)}"
            )

        metrics = _aggregate_metric_sums(metric_sums, evaluated_samples)
        fold_output = output_root / held_out_domain
        fold_output.mkdir(parents=True, exist_ok=True)

        comparison = torch.cat([
            preview_originals,
            preview_mean_reconstructions,
            preview_sampled_reconstructions,
        ], dim=0)
        _save_grid(comparison, fold_output / "reconstruction_comparison.png",
                   nrow=preview_originals.shape[0])

        prior_latent = torch.randn(
            num_prior_samples,
            model.latent_dim,
            dtype=torch.float32,
            device=resolved_device,
            generator=cuda_generator,
        )
        with torch.inference_mode():
            prior_samples = model.decoder(prior_latent)
        _save_grid(prior_samples, fold_output / "prior_samples.png", nrow=4)

        fold_report = {
            "held_out_domain": held_out_domain,
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": checkpoint_epoch,
            "target_test_samples": evaluated_samples,
            "metrics": metrics,
            "metric_definitions": {
                "mse": "Mean squared pixel error per image, averaged over images.",
                "mae": "Mean absolute pixel error per image, averaged over images.",
                "psnr_db": "Per-image PSNR in dB for pixel range [0,1], averaged over images.",
                "kl_divergence": "Diagonal-Gaussian KL to N(0,I), summed over latent dimensions and averaged over images.",
            },
            "reconstruction_preview": str(
                fold_output / "reconstruction_comparison.png"
            ),
            "prior_samples": str(fold_output / "prior_samples.png"),
            "target_test_accessed": True,
            "used_for_model_selection": False,
        }
        (fold_output / "metrics.json").write_text(
            json.dumps(fold_report, indent=2), encoding="utf-8"
        )
        fold_results[held_out_domain] = fold_report

        del model, checkpoint_state, target_loader, target_dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "status": "completed",
        "run_id": run_id,
        "device": str(resolved_device),
        "evaluation_protocol": "post-training held-out-domain test-only; reporting only",
        "target_test_accessed": True,
        "target_test_used_for_model_selection": False,
        "folds": fold_results,
        "output_directory": str(output_root),
    }
    (output_root / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
