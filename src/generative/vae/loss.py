
"""Loss functions for the ShiftForge convolutional VAE."""

from __future__ import annotations

import torch
import torch.nn as nn


class VAELossError(ValueError):
    """Raised when VAE loss inputs or configuration are invalid."""


class VAELoss(nn.Module):
    """Beta-weighted VAE objective with separate loss components."""

    def __init__(self, beta: float = 1.0) -> None:
        super().__init__()

        if isinstance(beta, bool) or not isinstance(beta, (int, float)):
            raise VAELossError("beta must be a numeric value.")

        if not torch.isfinite(torch.tensor(float(beta))).item() or beta < 0:
            raise VAELossError("beta must be finite and non-negative.")

        self.beta = float(beta)

    def forward(
        self,
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Calculate reconstruction, KL and total VAE losses."""

        tensors = {
            "reconstruction": reconstruction,
            "target": target,
            "mu": mu,
            "logvar": logvar,
        }

        for name, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor.")

            if not torch.is_floating_point(tensor):
                raise VAELossError(f"{name} must have a floating-point dtype.")

            if not torch.isfinite(tensor).all().item():
                raise VAELossError(f"{name} must contain only finite values.")

            if not tensor.is_cuda:
                raise VAELossError(
                    f"{name} must be on CUDA. CPU loss computation is not supported."
                )

        if reconstruction.shape != target.shape:
            raise VAELossError(
                "reconstruction and target must have identical shapes."
            )

        if reconstruction.ndim < 2:
            raise VAELossError(
                "Image tensors must include batch and feature dimensions."
            )

        if mu.shape != logvar.shape:
            raise VAELossError("mu and logvar must have identical shapes.")

        if mu.ndim != 2:
            raise VAELossError("mu and logvar must have shape (B, latent_dim).")

        batch_size = target.shape[0]

        if batch_size == 0 or mu.shape[0] != batch_size:
            raise VAELossError("All tensors must have the same non-empty batch.")

        devices = {tensor.device for tensor in tensors.values()}
        if len(devices) != 1:
            raise VAELossError("All tensors must be on the same device.")

        dtypes = {tensor.dtype for tensor in tensors.values()}
        if len(dtypes) != 1:
            raise VAELossError("All tensors must have the same dtype.")

        reconstruction_loss = (
            (reconstruction - target).pow(2)
            .flatten(start_dim=1)
            .sum(dim=1)
            .mean()
        )

        kl_per_sample = -0.5 * torch.sum(
            1.0 + logvar - mu.pow(2) - logvar.exp(),
            dim=1,
        )

        kl_loss = kl_per_sample.mean()

        total_loss = reconstruction_loss + self.beta * kl_loss

        return {
            "total_loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "kl_loss": kl_loss,
        }
