
"""CUDA-only training and validation engine for the ShiftForge VAE."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from src.deep_learning.training.engine import resolve_cuda_device


class VAETrainerError(RuntimeError):
    """Raised when VAE training or validation cannot proceed."""


def _unpack_vae_batch(batch: Any) -> torch.Tensor:
    """Extract images from a PACS batch; labels are intentionally ignored."""

    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError(
            "Each VAE batch must contain at least images and labels."
        )

    images = batch[0]

    if not isinstance(images, torch.Tensor):
        raise TypeError("Batch images must be a PyTorch tensor.")

    if images.ndim != 4:
        raise ValueError("Images must have shape (B, C, H, W).")

    if images.shape[0] == 0:
        raise ValueError("Empty batches are not supported.")

    if not torch.is_floating_point(images):
        raise ValueError("VAE images must have a floating-point dtype.")

    if not torch.isfinite(images).all().item():
        raise FloatingPointError("Input images contain non-finite values.")

    if images.min().item() < 0.0 or images.max().item() > 1.0:
        raise ValueError("VAE images must have values in [0, 1].")

    return images


def _validate_vae_components(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> None:
    """Move modules to CUDA and verify optimizer parameter placement."""

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch nn.Module.")

    if not isinstance(criterion, nn.Module):
        raise TypeError("criterion must be a PyTorch nn.Module.")

    if optimizer is not None and not isinstance(
        optimizer, torch.optim.Optimizer
    ):
        raise TypeError("optimizer must be a PyTorch optimizer.")

    model.to(device)
    criterion.to(device)

    model_parameters = list(model.parameters())

    if not model_parameters:
        raise VAETrainerError("VAE model has no parameters.")

    if any(parameter.device != device for parameter in model_parameters):
        raise RuntimeError(
            "All VAE model parameters must reside on the selected CUDA device."
        )

    criterion_parameters = list(criterion.parameters())

    if any(parameter.device != device for parameter in criterion_parameters):
        raise RuntimeError(
            "All criterion parameters must reside on the selected CUDA device."
        )

    if optimizer is not None:
        optimizer_parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]

        if not optimizer_parameters:
            raise VAETrainerError("Optimizer contains no parameters.")

        model_parameter_ids = {id(parameter) for parameter in model_parameters}
        optimizer_parameter_ids = {
            id(parameter) for parameter in optimizer_parameters
        }

        if not model_parameter_ids.issubset(optimizer_parameter_ids):
            raise VAETrainerError(
                "Optimizer must contain every VAE model parameter."
            )

        if any(parameter.device != device for parameter in optimizer_parameters):
            raise RuntimeError(
                "All optimizer parameters must reside on the selected CUDA device."
            )


def _validate_vae_outputs(
    outputs: Any,
    images: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Validate the dictionary returned by the VAE forward pass."""

    if not isinstance(outputs, dict):
        raise TypeError("VAE forward must return a dictionary.")

    required = {"reconstruction", "mu", "logvar", "latent"}

    if not required.issubset(outputs):
        raise ValueError(
            f"VAE output is missing keys: {sorted(required - set(outputs))}"
        )

    for name in required:
        value = outputs[name]

        if not isinstance(value, torch.Tensor):
            raise TypeError(f"VAE output '{name}' must be a tensor.")

        if not value.is_cuda:
            raise RuntimeError(
                f"VAE output '{name}' must reside on CUDA."
            )

        if value.device != images.device:
            raise RuntimeError(
                f"VAE output '{name}' is on a different device from the input."
            )

        if not torch.isfinite(value).all().item():
            raise FloatingPointError(
                f"VAE output '{name}' contains non-finite values."
            )

    if outputs["reconstruction"].shape != images.shape:
        raise ValueError(
            "VAE reconstruction shape must match the input image shape."
        )

    return outputs


def _validate_vae_losses(
    losses: Any,
) -> dict[str, torch.Tensor]:
    """Validate scalar VAE loss components."""

    required = {
        "total_loss",
        "reconstruction_loss",
        "kl_loss",
    }

    if not isinstance(losses, dict):
        raise TypeError("VAE criterion must return a dictionary.")

    if not required.issubset(losses):
        raise ValueError(
            f"VAE loss output is missing keys: {sorted(required - set(losses))}"
        )

    validated = {}

    for name in required:
        value = losses[name]

        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Loss '{name}' must be a tensor.")

        if value.ndim != 0:
            raise ValueError(f"Loss '{name}' must be a scalar tensor.")

        if not value.is_cuda:
            raise RuntimeError(f"Loss '{name}' must be computed on CUDA.")

        if not torch.isfinite(value).item():
            raise FloatingPointError(
                f"Non-finite VAE loss encountered: {name}."
            )

        validated[name] = value

    return validated


def _build_epoch_metrics(
    totals: dict[str, float],
    samples: int,
    batches: int,
) -> dict[str, float | int]:
    """Return sample-weighted epoch metrics."""

    if (
        isinstance(samples, bool)
        or not isinstance(samples, int)
        or isinstance(batches, bool)
        or not isinstance(batches, int)
        or samples <= 0
        or batches <= 0
    ):
        raise ValueError("The DataLoader produced no valid samples or batches.")

    required = ("total_loss", "reconstruction_loss", "kl_loss")
    for name in required:
        if name not in totals:
            raise ValueError(f"Missing accumulated metric: {name}.")

        value = totals[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Accumulated metric '{name}' must be numeric.")
        if not math.isfinite(float(value)):
            raise FloatingPointError(
                f"Accumulated metric '{name}' is non-finite."
            )
        if value < 0:
            raise ValueError(
                f"Accumulated metric '{name}' cannot be negative."
            )

    metrics = {name: float(totals[name]) / samples for name in required}
    for name, value in metrics.items():
        if not math.isfinite(value):
            raise FloatingPointError(
                f"Epoch metric '{name}' is non-finite after aggregation."
            )

    return {**metrics, "samples": samples, "batches": batches}


def train_vae_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str | None = None,
    gradient_clip_norm: float | None = None,
) -> dict[str, float | int]:
    """Train one VAE epoch exclusively on CUDA."""

    if not hasattr(dataloader, "__iter__"):
        raise TypeError("dataloader must be iterable.")

    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a PyTorch optimizer.")

    if gradient_clip_norm is not None:
        if (
            isinstance(gradient_clip_norm, bool)
            or not isinstance(gradient_clip_norm, (int, float))
        ):
            raise TypeError("gradient_clip_norm must be numeric or None.")

        if gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive.")

    resolved_device = resolve_cuda_device(device)

    _validate_vae_components(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=resolved_device,
    )

    model.train()

    totals = {
        "total_loss": 0.0,
        "reconstruction_loss": 0.0,
        "kl_loss": 0.0,
    }

    total_samples = 0
    total_batches = 0

    for batch in dataloader:
        images = _unpack_vae_batch(batch)
        images = images.to(
            device=resolved_device,
            dtype=torch.float32,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        outputs = _validate_vae_outputs(outputs, images)

        losses = criterion(
            reconstruction=outputs["reconstruction"],
            target=images,
            mu=outputs["mu"],
            logvar=outputs["logvar"],
        )
        losses = _validate_vae_losses(losses)

        losses["total_loss"].backward()

        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]

        if not gradients:
            raise VAETrainerError(
                "No gradients were produced by the VAE backward pass."
            )

        for gradient in gradients:
            if not torch.isfinite(gradient).all().item():
                raise FloatingPointError(
                    "Non-finite VAE gradients encountered."
                )

        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float(gradient_clip_norm),
                error_if_nonfinite=True,
            )

        optimizer.step()

        batch_size = images.shape[0]

        for name in totals:
            totals[name] += losses[name].detach().item() * batch_size

        total_samples += batch_size
        total_batches += 1

    return _build_epoch_metrics(
        totals,
        samples=total_samples,
        batches=total_batches,
    )


def validate_vae(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device | str | None = None,
) -> dict[str, float | int]:
    """Validate a VAE on CUDA without gradient or parameter updates."""

    if not hasattr(dataloader, "__iter__"):
        raise TypeError("dataloader must be iterable.")

    resolved_device = resolve_cuda_device(device)

    _validate_vae_components(
        model=model,
        criterion=criterion,
        optimizer=None,
        device=resolved_device,
    )

    previous_training_mode = model.training
    model.eval()

    totals = {
        "total_loss": 0.0,
        "reconstruction_loss": 0.0,
        "kl_loss": 0.0,
    }

    total_samples = 0
    total_batches = 0

    try:
        with torch.inference_mode():
            for batch in dataloader:
                images = _unpack_vae_batch(batch)
                images = images.to(
                    device=resolved_device,
                    dtype=torch.float32,
                    non_blocking=True,
                )

                outputs = model(images)
                outputs = _validate_vae_outputs(outputs, images)

                losses = criterion(
                    reconstruction=outputs["reconstruction"],
                    target=images,
                    mu=outputs["mu"],
                    logvar=outputs["logvar"],
                )
                losses = _validate_vae_losses(losses)

                batch_size = images.shape[0]

                for name in totals:
                    totals[name] += losses[name].item() * batch_size

                total_samples += batch_size
                total_batches += 1

    finally:
        model.train(previous_training_mode)

    return _build_epoch_metrics(
        totals,
        samples=total_samples,
        batches=total_batches,
    )
