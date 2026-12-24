"""Leakage-aware CUDA-only latent diagnostics for trained PACS VAE LODO folds.

Diagnostics are reporting-only. Source cross-validation and held-out target-test
splits are analyzed separately; neither is used to alter checkpoints or select
models. The held-out target test is accessed only after training is complete.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.pacs_dataset import PACSImageDataset, read_official_split
from src.generative.vae.factory import build_vae_components
from src.utils.config import load_project_configs, load_vae_config
from src.generative.vae.experiment_config import load_vae_experiment_config


class VAELatentDiagnosticsError(RuntimeError):
    """Raised when VAE latent diagnostics cannot be completed."""


ACTIVE_UNIT_VARIANCE_THRESHOLD = 1e-2


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id.strip():
        raise VAELatentDiagnosticsError("run_id must be a non-empty string.")
    if run_id in {".", ".."} or "/" in run_id or "\\" in run_id:
        raise VAELatentDiagnosticsError("run_id must be a single directory name.")
    return run_id


def _resolve_cuda_device(device: torch.device | str | None) -> torch.device:
    if not torch.cuda.is_available():
        raise VAELatentDiagnosticsError(
            "CUDA is unavailable. Latent diagnostics are CUDA-only; CPU fallback is prohibited."
        )
    resolved = torch.device("cuda" if device is None else device)
    if resolved.type != "cuda":
        raise VAELatentDiagnosticsError("Latent diagnostics require a CUDA device.")
    try:
        torch.cuda.get_device_properties(resolved)
    except Exception as exc:
        raise VAELatentDiagnosticsError(
            f"Requested CUDA device is unavailable: {resolved}"
        ) from exc
    return resolved


def _validate_latent_batch(
    mu: torch.Tensor,
    logvar: torch.Tensor,
) -> None:
    if not isinstance(mu, torch.Tensor) or not isinstance(logvar, torch.Tensor):
        raise VAELatentDiagnosticsError("mu and logvar must be tensors.")
    if not mu.is_cuda or not logvar.is_cuda:
        raise VAELatentDiagnosticsError("Latent diagnostics require CUDA tensors.")
    if mu.ndim != 2 or logvar.shape != mu.shape:
        raise VAELatentDiagnosticsError(
            "mu and logvar must have identical (batch, latent_dim) shapes."
        )
    if mu.shape[0] == 0 or mu.shape[1] == 0:
        raise VAELatentDiagnosticsError("Latent batches cannot be empty.")
    if mu.dtype != logvar.dtype or mu.device != logvar.device:
        raise VAELatentDiagnosticsError(
            "mu and logvar must share dtype and CUDA device."
        )
    if not torch.isfinite(mu).all() or not torch.isfinite(logvar).all():
        raise VAELatentDiagnosticsError("Latent parameters contain non-finite values.")


def _finalize_latent_sums(
    *,
    count: int,
    sum_mu: torch.Tensor,
    sum_mu_squared: torch.Tensor,
    sum_posterior_variance: torch.Tensor,
    sum_logvar: torch.Tensor,
    sum_kl: torch.Tensor,
    active_unit_variance_threshold: float = ACTIVE_UNIT_VARIANCE_THRESHOLD,
) -> dict[str, Any]:
    """Convert accumulated per-dimension sufficient statistics to JSON-safe data.

    The aggregated-posterior variance uses Var_x[mu(x)] + E_x[Var(z|x)].
    The resulting moment-matched Gaussian KL is a diagnostic approximation,
    not the exact KL of the generally non-Gaussian aggregated posterior.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise VAELatentDiagnosticsError("count must be a positive integer.")
    if (
        isinstance(active_unit_variance_threshold, bool)
        or not isinstance(active_unit_variance_threshold, (int, float))
        or not math.isfinite(float(active_unit_variance_threshold))
        or active_unit_variance_threshold < 0
    ):
        raise VAELatentDiagnosticsError(
            "active_unit_variance_threshold must be finite and non-negative."
        )

    vectors = (
        sum_mu,
        sum_mu_squared,
        sum_posterior_variance,
        sum_logvar,
        sum_kl,
    )
    if any(not isinstance(value, torch.Tensor) or value.ndim != 1 for value in vectors):
        raise VAELatentDiagnosticsError("All accumulated latent statistics must be vectors.")
    if len({tuple(value.shape) for value in vectors}) != 1:
        raise VAELatentDiagnosticsError("Accumulated latent statistic shapes must match.")
    if any(not torch.isfinite(value).all() for value in vectors):
        raise VAELatentDiagnosticsError("Accumulated latent statistics must be finite.")

    mean_mu = sum_mu / count
    variance_mu = (sum_mu_squared / count - mean_mu.square()).clamp_min(0.0)
    mean_posterior_variance = sum_posterior_variance / count
    mean_logvar = sum_logvar / count
    mean_kl_per_dimension = sum_kl / count

    aggregate_mean = mean_mu
    aggregate_variance = (variance_mu + mean_posterior_variance).clamp_min(1e-12)

    # Moment-matched Gaussian approximation to KL(q_agg(z) || N(0,I)).
    moment_matched_kl_per_dimension = 0.5 * (
        aggregate_mean.square() + aggregate_variance
        - 1.0 - torch.log(aggregate_variance)
    )

    active = variance_mu > float(active_unit_variance_threshold)

    def values(tensor: torch.Tensor) -> list[float]:
        return [float(item) for item in tensor.detach().cpu().tolist()]

    return {
        "sample_count": count,
        "latent_dim": int(mean_mu.numel()),
        "active_unit_variance_threshold": float(active_unit_variance_threshold),
        "active_unit_count": int(active.sum().item()),
        "active_unit_fraction": float(active.float().mean().item()),
        "mean_posterior_kl_total": float(mean_kl_per_dimension.sum().item()),
        "mean_kl_per_dimension": values(mean_kl_per_dimension),
        "mean_posterior_mu": values(mean_mu),
        "variance_of_posterior_mu": values(variance_mu),
        "mean_posterior_variance": values(mean_posterior_variance),
        "mean_posterior_logvar": values(mean_logvar),
        "aggregated_posterior_moment_mean": values(aggregate_mean),
        "aggregated_posterior_moment_variance": values(aggregate_variance),
        "moment_matched_aggregated_posterior_kl_total": float(
            moment_matched_kl_per_dimension.sum().item()
        ),
        "moment_matched_aggregated_posterior_kl_per_dimension": values(
            moment_matched_kl_per_dimension
        ),
        "interpretation_notes": [
            "Active units are counted using Var_x[mu_j(x)] > 1e-2; this is a declared heuristic, not a universal criterion.",
            "Aggregated-posterior variance is estimated as Var_x[mu_j(x)] + E_x[exp(logvar_j(x))].",
            "Moment-matched Gaussian KL is only a first-two-moment approximation; it is not the exact KL of the aggregated posterior mixture.",
            "These diagnostics are descriptive and must not be used for checkpoint selection or hyperparameter tuning.",
        ],
    }


def _new_accumulators(latent_dim: int, device: torch.device) -> dict[str, Any]:
    return {
        "count": 0,
        "sum_mu": torch.zeros(latent_dim, dtype=torch.float64, device=device),
        "sum_mu_squared": torch.zeros(latent_dim, dtype=torch.float64, device=device),
        "sum_posterior_variance": torch.zeros(
            latent_dim, dtype=torch.float64, device=device
        ),
        "sum_logvar": torch.zeros(latent_dim, dtype=torch.float64, device=device),
        "sum_kl": torch.zeros(latent_dim, dtype=torch.float64, device=device),
    }


def _accumulate_batch(
    accumulators: dict[str, Any],
    mu: torch.Tensor,
    logvar: torch.Tensor,
) -> None:
    _validate_latent_batch(mu, logvar)
    if mu.shape[1] != accumulators["sum_mu"].numel():
        raise VAELatentDiagnosticsError("Latent dimension changed between batches.")

    mu64 = mu.to(dtype=torch.float64)
    logvar64 = logvar.to(dtype=torch.float64)
    posterior_variance = torch.exp(logvar64)
    kl = 0.5 * (mu64.square() + posterior_variance - 1.0 - logvar64)

    accumulators["count"] += int(mu.shape[0])
    accumulators["sum_mu"] += mu64.sum(dim=0)
    accumulators["sum_mu_squared"] += mu64.square().sum(dim=0)
    accumulators["sum_posterior_variance"] += posterior_variance.sum(dim=0)
    accumulators["sum_logvar"] += logvar64.sum(dim=0)
    accumulators["sum_kl"] += kl.sum(dim=0)


def _load_checkpoint(path: Path) -> tuple[dict[str, Any], int]:
    if not path.is_file():
        raise FileNotFoundError(f"VAE best checkpoint not found: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise VAELatentDiagnosticsError(f"Could not read checkpoint: {path}") from exc
    if not isinstance(state, dict) or not isinstance(state.get("model_state_dict"), dict):
        raise VAELatentDiagnosticsError(f"Invalid model_state_dict in checkpoint: {path}")
    epoch = state.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
        raise VAELatentDiagnosticsError(f"Invalid checkpoint epoch: {path}")
    return state, epoch


def _build_diagnostic_loaders(
    *,
    held_out_domain: str,
    domains: list[str],
    classes: list[str],
    paths: dict[str, Path],
    image_size: int,
    batch_size: int,
) -> dict[str, DataLoader]:
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    source_records = []
    for source_domain in domains:
        if source_domain == held_out_domain:
            continue
        source_records.extend(
            read_official_split(
                domain=source_domain,
                split="crossval",
                split_directory=paths["official_split_directory"],
                image_root=paths["image_root"],
                dataset_root=paths["root"],
                classes=classes,
            )
        )

    target_records = read_official_split(
        domain=held_out_domain,
        split="test",
        split_directory=paths["official_split_directory"],
        image_root=paths["image_root"],
        dataset_root=paths["root"],
        classes=classes,
    )

    source_dataset = PACSImageDataset(source_records, transform=transform)
    target_dataset = PACSImageDataset(target_records, transform=transform)

    return {
        "source_validation": DataLoader(
            source_dataset, batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=True, drop_last=False,
        ),
        "held_out_target_test": DataLoader(
            target_dataset, batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=True, drop_last=False,
        ),
    }


def _diagnose_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    latent_dim: int,
    device: torch.device,
) -> dict[str, Any]:
    accumulators = _new_accumulators(latent_dim, device)
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            if not isinstance(batch, (tuple, list)) or len(batch) < 1:
                raise VAELatentDiagnosticsError("Dataset batch has an invalid structure.")
            images = batch[0]
            if not isinstance(images, torch.Tensor):
                raise VAELatentDiagnosticsError("Dataset images must be tensors.")
            images = images.to(device, non_blocking=True)
            if not torch.isfinite(images).all():
                raise VAELatentDiagnosticsError("Input images contain non-finite values.")
            if images.min().item() < 0.0 or images.max().item() > 1.0:
                raise VAELatentDiagnosticsError("Input images must be in [0, 1].")
            mu, logvar = model.encoder(images)
            _accumulate_batch(accumulators, mu, logvar)

    if accumulators["count"] != len(loader.dataset):
        raise VAELatentDiagnosticsError(
            f"Diagnostic sample count mismatch: {accumulators['count']} != {len(loader.dataset)}"
        )

    return _finalize_latent_sums(
        count=accumulators["count"],
        sum_mu=accumulators["sum_mu"],
        sum_mu_squared=accumulators["sum_mu_squared"],
        sum_posterior_variance=accumulators["sum_posterior_variance"],
        sum_logvar=accumulators["sum_logvar"],
        sum_kl=accumulators["sum_kl"],
    )


def evaluate_vae_latent_diagnostics(
    project_root: str | Path,
    run_id: str,
    *,
    batch_size: int = 4,
    device: torch.device | str | None = None,
    output_directory: str | Path | None = None,
) -> dict[str, Any]:
    """Run post-training latent diagnostics for all four VAE PACS LODO folds."""
    run_id = _validate_run_id(run_id)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise VAELatentDiagnosticsError("batch_size must be a positive integer.")

    root = Path(project_root).resolve()
    if not root.is_dir():
        raise VAELatentDiagnosticsError(f"Project root does not exist: {root}")

    run_directory = (
        root / "outputs" / "experiments" / "vae-pacs-lodo" / run_id
    ).resolve()
    expected_parent = (root / "outputs" / "experiments" / "vae-pacs-lodo").resolve()
    if expected_parent not in run_directory.parents:
        raise VAELatentDiagnosticsError("Run directory escapes the experiment directory.")
    if not run_directory.is_dir():
        raise FileNotFoundError(f"Training run directory not found: {run_directory}")

    metadata_path = run_directory / "run_metadata.json"
    if not metadata_path.is_file():
        raise VAELatentDiagnosticsError("Training run metadata is missing.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "completed":
        raise VAELatentDiagnosticsError(
            "Latent diagnostics require a completed training run."
        )

    resolved_device = _resolve_cuda_device(device)
    experiment_config = load_vae_experiment_config(root)
    model_config = load_vae_config(root)
    project_config = load_project_configs(root, require_dataset_files=True)

    domains = experiment_config["experiment"]["held_out_domains"]
    classes = project_config["pacs"]["dataset"]["classes"]
    paths = project_config["pacs_paths"]
    image_size = model_config["model"]["image_size"]
    latent_dim = model_config["model"]["latent_dim"]

    if output_directory is None:
        output_root = (
            root / "outputs" / "evaluations" / "vae-pacs-latent-diagnostics" / run_id
        ).resolve()
    else:
        candidate = Path(output_directory)
        if not candidate.is_absolute():
            candidate = root / candidate
        output_root = candidate.resolve()

    try:
        output_root.relative_to(root)
    except ValueError as exc:
        raise VAELatentDiagnosticsError(
            "Diagnostic output must remain inside the ShiftForge project root."
        ) from exc

    if (output_root / "latent_diagnostics_summary.json").exists():
        raise VAELatentDiagnosticsError(
            f"Diagnostic summary already exists; refusing to overwrite: {output_root}"
        )
    output_root.mkdir(parents=True, exist_ok=True)

    fold_results: dict[str, Any] = {}
    for held_out_domain in domains:
        checkpoint_path = (
            run_directory / held_out_domain / "checkpoints" / "best.pt"
        )
        checkpoint_state, checkpoint_epoch = _load_checkpoint(checkpoint_path)

        loaders = _build_diagnostic_loaders(
            held_out_domain=held_out_domain,
            domains=domains,
            classes=classes,
            paths=paths,
            image_size=image_size,
            batch_size=batch_size,
        )

        model, _ = build_vae_components(model_config)
        model = model.to(resolved_device)
        try:
            model.load_state_dict(checkpoint_state["model_state_dict"], strict=True)
        except Exception as exc:
            raise VAELatentDiagnosticsError(
                f"Checkpoint/model architecture mismatch for {held_out_domain}."
            ) from exc
        model.eval()

        split_results = {
            split_name: _diagnose_loader(
                model,
                loader,
                latent_dim=latent_dim,
                device=resolved_device,
            )
            for split_name, loader in loaders.items()
        }

        fold_report = {
            "held_out_domain": held_out_domain,
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": checkpoint_epoch,
            "splits": split_results,
            "source_validation_accessed": True,
            "held_out_target_test_accessed": True,
            "used_for_model_selection": False,
        }
        fold_directory = output_root / held_out_domain
        fold_directory.mkdir(parents=True, exist_ok=True)
        (fold_directory / "latent_diagnostics.json").write_text(
            json.dumps(fold_report, indent=2), encoding="utf-8"
        )
        fold_results[held_out_domain] = fold_report

        del model, checkpoint_state, loaders
        torch.cuda.empty_cache()

    summary = {
        "status": "completed",
        "run_id": run_id,
        "device": str(resolved_device),
        "latent_dim": latent_dim,
        "active_unit_variance_threshold": ACTIVE_UNIT_VARIANCE_THRESHOLD,
        "protocol": (
            "post-training reporting-only; source crossval and held-out target "
            "test analyzed separately; no checkpoint selection or tuning"
        ),
        "source_validation_accessed": True,
        "held_out_target_test_accessed": True,
        "held_out_target_test_used_for_model_selection": False,
        "folds": fold_results,
        "output_directory": str(output_root),
    }
    (output_root / "latent_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
