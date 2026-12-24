"""Read-only CUDA gradient audit for an existing ShiftForge VAE run.

This script:
- loads each fold's existing best.pt checkpoint (CPU deserialization only);
- builds source-only validation loaders;
- computes reconstruction and KL gradients on CUDA;
- NEVER calls optimizer.step(), modifies a checkpoint, or reads held-out target test data;
- writes a new JSON report and refuses to overwrite an existing report.

Run from the ShiftForge project root:
    python scripts/diagnostics/vae_gradient_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import math
from pathlib import Path
from typing import Any

import torch

from src.generative.vae.dataloader import build_vae_lodo_dataloaders
from src.generative.vae.factory import build_vae_components
from src.generative.vae.experiment_config import load_vae_experiment_config
from src.utils.config import load_project_configs, load_vae_config


RUN_ID = "20261219T220404_3fe430b8"
MAX_BATCHES_PER_FOLD = 8
BATCH_SIZE = 4
DEVICE = "cuda:0"
SEED = 42


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This diagnostic is CUDA-only; stopping."
        )
    device = torch.device(DEVICE)
    torch.cuda.get_device_properties(device)
    return device


def _flat_grad(
    gradients: tuple[torch.Tensor | None, ...],
    parameters: list[torch.nn.Parameter],
) -> torch.Tensor:
    pieces = []
    for grad, parameter in zip(gradients, parameters):
        if grad is None:
            pieces.append(torch.zeros_like(parameter, memory_format=torch.contiguous_format).reshape(-1))
        else:
            pieces.append(grad.detach().reshape(-1))
    if not pieces:
        return torch.zeros(0, device=parameters[0].device if parameters else "cuda")
    return torch.cat(pieces)


def _norm(vector: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(vector).detach().item())


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    na = torch.linalg.vector_norm(a)
    nb = torch.linalg.vector_norm(b)
    denominator = na * nb
    if denominator.item() == 0:
        return None
    return float(torch.dot(a, b).div(denominator).detach().item())


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _load_checkpoint(path: Path) -> tuple[dict[str, Any], int]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or not isinstance(state.get("model_state_dict"), dict):
        raise RuntimeError(f"Invalid checkpoint structure: {path}")
    epoch = state.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
        raise RuntimeError(f"Invalid checkpoint epoch: {path}")
    return state, epoch


def _audit_fold(
    *,
    root: Path,
    run_directory: Path,
    domain: str,
    domains: list[str],
    classes: list[str],
    paths: dict[str, Path],
    model_config: dict[str, Any],
    experiment_config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    checkpoint_path = run_directory / domain / "checkpoints" / "best.pt"
    checkpoint, checkpoint_epoch = _load_checkpoint(checkpoint_path)

    data_cfg = experiment_config["data"]
    train_cfg = experiment_config["training"]
    image_size = model_config["model"]["image_size"]
    latent_dim = model_config["model"]["latent_dim"]

    loaders = build_vae_lodo_dataloaders(
        held_out_domain=domain,
        domains=domains,
        classes=classes,
        split_directory=paths["official_split_directory"],
        image_root=paths["image_root"],
        dataset_root=paths["root"],
        batch_size=BATCH_SIZE,
        seed=SEED,
        image_size=image_size,
        num_workers=0,
        pin_memory=bool(data_cfg["pin_memory"]),
        persistent_workers=False,
        prefetch_factor=int(data_cfg["prefetch_factor"]),
    )
    validation_loader = loaders["validation"]

    model, criterion = build_vae_components(model_config)
    model = model.to(device)
    criterion = criterion.to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    # eval mode freezes BatchNorm running statistics. Gradients remain enabled.
    model.eval()

    encoder_parameters = [
        parameter for parameter in model.encoder.parameters()
        if parameter.requires_grad
    ]
    decoder_parameters = [
        parameter for parameter in model.decoder.parameters()
        if parameter.requires_grad
    ]

    encoder_rec_norms: list[float] = []
    encoder_kl_norms: list[float] = []
    encoder_beta_kl_norms: list[float] = []
    decoder_rec_norms: list[float] = []
    decoder_kl_norms: list[float] = []
    encoder_cosines: list[float] = []
    rec_values: list[float] = []
    kl_values: list[float] = []
    total_values: list[float] = []
    sample_count = 0
    batch_count = 0
    beta = float(model_config["loss"]["beta"])

    # Fixed seed makes the stochastic reparameterization reproducible per fold.
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    for batch in validation_loader:
        if batch_count >= MAX_BATCHES_PER_FOLD:
            break
        if not isinstance(batch, (tuple, list)) or len(batch) < 1:
            raise RuntimeError("Unexpected validation batch structure.")
        images = batch[0]
        if not isinstance(images, torch.Tensor):
            raise TypeError("Validation images must be tensors.")
        images = images.to(device=device, dtype=torch.float32, non_blocking=True)

        if not torch.isfinite(images).all().item():
            raise FloatingPointError("Non-finite validation images encountered.")
        if images.min().item() < 0.0 or images.max().item() > 1.0:
            raise ValueError("VAE validation images must be in [0, 1].")

        model.zero_grad(set_to_none=True)
        outputs = model(images)
        losses = criterion(
            reconstruction=outputs["reconstruction"],
            target=images,
            mu=outputs["mu"],
            logvar=outputs["logvar"],
        )

        rec_encoder_grads = torch.autograd.grad(
            losses["reconstruction_loss"],
            encoder_parameters,
            retain_graph=True,
            allow_unused=True,
        )
        kl_encoder_grads = torch.autograd.grad(
            losses["kl_loss"],
            encoder_parameters,
            retain_graph=True,
            allow_unused=True,
        )
        rec_decoder_grads = torch.autograd.grad(
            losses["reconstruction_loss"],
            decoder_parameters,
            retain_graph=True,
            allow_unused=True,
        )
        kl_decoder_grads = torch.autograd.grad(
            losses["kl_loss"],
            decoder_parameters,
            retain_graph=False,
            allow_unused=True,
        )

        rec_encoder_vector = _flat_grad(rec_encoder_grads, encoder_parameters)
        kl_encoder_vector = _flat_grad(kl_encoder_grads, encoder_parameters)
        beta_kl_encoder_vector = beta * kl_encoder_vector
        rec_decoder_vector = _flat_grad(rec_decoder_grads, decoder_parameters)
        kl_decoder_vector = _flat_grad(kl_decoder_grads, decoder_parameters)

        rec_encoder_norm = _norm(rec_encoder_vector)
        kl_encoder_norm = _norm(kl_encoder_vector)
        beta_kl_encoder_norm = _norm(beta_kl_encoder_vector)
        rec_decoder_norm = _norm(rec_decoder_vector)
        kl_decoder_norm = _norm(kl_decoder_vector)

        encoder_rec_norms.append(rec_encoder_norm)
        encoder_kl_norms.append(kl_encoder_norm)
        encoder_beta_kl_norms.append(beta_kl_encoder_norm)
        decoder_rec_norms.append(rec_decoder_norm)
        decoder_kl_norms.append(kl_decoder_norm)
        cosine = _cosine(rec_encoder_vector, beta_kl_encoder_vector)
        if cosine is not None:
            encoder_cosines.append(cosine)

        rec_values.append(float(losses["reconstruction_loss"].detach().item()))
        kl_values.append(float(losses["kl_loss"].detach().item()))
        total_values.append(float(losses["total_loss"].detach().item()))
        sample_count += int(images.shape[0])
        batch_count += 1

        del outputs, losses, rec_encoder_grads, kl_encoder_grads
        del rec_decoder_grads, kl_decoder_grads
        del rec_encoder_vector, kl_encoder_vector, beta_kl_encoder_vector
        del rec_decoder_vector, kl_decoder_vector
        model.zero_grad(set_to_none=True)

    if batch_count == 0:
        raise RuntimeError(f"No source validation batches processed for {domain}.")

    def stats(values: list[float]) -> dict[str, float | None]:
        return {"mean": _mean(values), "median": _median(values)}

    return {
        "held_out_domain": domain,
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_path": str(checkpoint_path),
        "data_split_used": "source_domain_crossval_only",
        "held_out_target_test_accessed": False,
        "batch_count": batch_count,
        "sample_count": sample_count,
        "beta": beta,
        "loss_values_per_batch": {
            "reconstruction_loss": stats(rec_values),
            "kl_loss_unweighted": stats(kl_values),
            "total_loss": stats(total_values),
        },
        "gradient_norms_per_batch": {
            "encoder_reconstruction": stats(encoder_rec_norms),
            "encoder_kl_unweighted": stats(encoder_kl_norms),
            "encoder_beta_weighted_kl": stats(encoder_beta_kl_norms),
            "decoder_reconstruction": stats(decoder_rec_norms),
            "decoder_kl": stats(decoder_kl_norms),
        },
        "encoder_reconstruction_vs_beta_kl_gradient_norm_ratio": {
            "mean_of_batch_ratios": _mean([
                rec / kl if kl > 0 else math.inf
                for rec, kl in zip(encoder_rec_norms, encoder_beta_kl_norms)
            ]),
            "note": "Ratio of gradient L2 norms; not a percentage of total optimization influence.",
        },
        "encoder_reconstruction_vs_beta_kl_gradient_cosine": {
            "mean": _mean(encoder_cosines),
            "median": _median(encoder_cosines),
            "note": "Cosine near -1 indicates opposing directions; near +1 aligned directions; near 0 orthogonal directions.",
        },
    }


def main() -> None:
    root = Path.cwd().resolve()
    device = _require_cuda()

    run_directory = (
        root / "outputs" / "experiments" / "vae-pacs-lodo" / RUN_ID
    ).resolve()
    expected_parent = (root / "outputs" / "experiments" / "vae-pacs-lodo").resolve()
    if expected_parent not in run_directory.parents or not run_directory.is_dir():
        raise RuntimeError(f"Training run directory is invalid: {run_directory}")

    metadata_path = run_directory / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "completed":
        raise RuntimeError("Read-only audit requires a completed training run.")

    experiment_config = load_vae_experiment_config(root)
    model_config = load_vae_config(root)
    project_config = load_project_configs(root, require_dataset_files=True)
    domains = list(experiment_config["experiment"]["held_out_domains"])
    classes = list(project_config["pacs"]["dataset"]["classes"])
    paths = project_config["pacs_paths"]

    output_directory = (
        root / "outputs" / "diagnostics" / "vae-gradient-audit" / RUN_ID
    ).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    report_path = output_directory / "gradient_audit_summary.json"
    if report_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing diagnostic report: {report_path}"
        )

    results = {}
    for domain in domains:
        print(f"Auditing {domain} on {device} ...")
        results[domain] = _audit_fold(
            root=root,
            run_directory=run_directory,
            domain=domain,
            domains=domains,
            classes=classes,
            paths=paths,
            model_config=model_config,
            experiment_config=experiment_config,
            device=device,
        )
        torch.cuda.empty_cache()

    report = {
        "status": "completed",
        "run_id": RUN_ID,
        "device": str(device),
        "protocol": (
            "read-only gradient diagnostics; source crossval only; "
            "no optimizer step; no checkpoint writes; no held-out target test access"
        ),
        "max_batches_per_fold": MAX_BATCHES_PER_FOLD,
        "batch_size": BATCH_SIZE,
        "folds": results,
        "output_file": str(report_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nGradient audit completed.")
    print("Output:", report_path)
    print("Device:", device)
    print("Folds:", len(results))
    print("Target test accessed: False")
    print("Optimizer steps: 0")
    print("Checkpoint files modified: False")


if __name__ == "__main__":
    main()
