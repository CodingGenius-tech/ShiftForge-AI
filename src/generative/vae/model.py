
"""Compact convolutional Variational Autoencoder for ShiftForge AI."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.deep_learning.training.engine import resolve_cuda_device


class VAEError(ValueError):
    """Raised when VAE inputs or configuration are invalid."""


class ConvEncoder(nn.Module):
    """Convolutional encoder producing Gaussian latent parameters."""

    def __init__(
        self,
        input_channels: int = 3,
        image_size: int = 224,
        latent_dim: int = 128,
    ) -> None:
        super().__init__()

        self.image_size = image_size
        self.latent_dim = latent_dim

        channels = [input_channels, 32, 64, 96, 128, 128]

        blocks = []
        for in_channels, out_channels in zip(channels[:-1], channels[1:]):
            blocks.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                ),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(0.2, inplace=True),
            ])

        self.features = nn.Sequential(*blocks)

        feature_size = image_size // 32
        self.feature_shape = (128, feature_size, feature_size)
        flattened_size = 128 * feature_size * feature_size

        self.fc_mu = nn.Linear(flattened_size, latent_dim)
        self.fc_logvar = nn.Linear(flattened_size, latent_dim)

    def forward(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(images)
        features = torch.flatten(features, start_dim=1)

        return self.fc_mu(features), self.fc_logvar(features)


class ConvDecoder(nn.Module):
    """Convolutional decoder reconstructing RGB images."""

    def __init__(
        self,
        output_channels: int = 3,
        image_size: int = 224,
        latent_dim: int = 128,
    ) -> None:
        super().__init__()

        feature_size = image_size // 32
        self.feature_shape = (128, feature_size, feature_size)

        flattened_size = 128 * feature_size * feature_size
        self.fc = nn.Linear(latent_dim, flattened_size)

        channels = [128, 128, 96, 64, 32, output_channels]

        blocks = []
        for index, (in_channels, out_channels) in enumerate(
            zip(channels[:-1], channels[1:])
        ):
            blocks.append(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                )
            )

            if index < len(channels) - 2:
                blocks.extend([
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ])

        blocks.append(nn.Sigmoid())
        self.network = nn.Sequential(*blocks)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        features = self.fc(latent)
        features = features.view(latent.shape[0], *self.feature_shape)
        return self.network(features)


class ConvolutionalVAE(nn.Module):
    """Unconditional convolutional Variational Autoencoder."""

    def __init__(
        self,
        input_channels: int = 3,
        image_size: int = 224,
        latent_dim: int = 128,
    ) -> None:
        super().__init__()

        if isinstance(input_channels, bool) or not isinstance(input_channels, int):
            raise VAEError("input_channels must be an integer.")
        if input_channels <= 0:
            raise VAEError("input_channels must be positive.")

        if isinstance(image_size, bool) or not isinstance(image_size, int):
            raise VAEError("image_size must be an integer.")
        if image_size <= 0 or image_size % 32 != 0:
            raise VAEError("image_size must be a positive multiple of 32.")

        if isinstance(latent_dim, bool) or not isinstance(latent_dim, int):
            raise VAEError("latent_dim must be an integer.")
        if latent_dim <= 0:
            raise VAEError("latent_dim must be positive.")

        self.input_channels = input_channels
        self.image_size = image_size
        self.latent_dim = latent_dim

        self.encoder = ConvEncoder(
            input_channels=input_channels,
            image_size=image_size,
            latent_dim=latent_dim,
        )
        self.decoder = ConvDecoder(
            output_channels=input_channels,
            image_size=image_size,
            latent_dim=latent_dim,
        )

    @staticmethod
    def reparameterize(
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> torch.Tensor:
        """Sample z using the differentiable reparameterization trick."""

        if mu.shape != logvar.shape:
            raise VAEError("mu and logvar must have identical shapes.")

        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    def forward(
        self, images: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if not images.is_cuda:
            raise RuntimeError(
        "VAE forward computation requires CUDA. CPU execution is not supported."
        )

        parameter = next(self.parameters())
        if parameter.device != images.device:
            raise RuntimeError(
        "VAE parameters and input images must be on the same CUDA device."
        )
        if not isinstance(images, torch.Tensor):
            raise TypeError("images must be a torch.Tensor.")

        if images.ndim != 4:
            raise VAEError("images must have shape (B, C, H, W).")

        expected = (
            self.input_channels,
            self.image_size,
            self.image_size,
        )

        if tuple(images.shape[1:]) != expected:
            raise VAEError(
                f"Expected image shape (B, {expected[0]}, "
                f"{expected[1]}, {expected[2]})."
        )

        if not torch.is_floating_point(images):
            raise VAEError("images must have a floating-point dtype.")

        if not torch.isfinite(images).all().item():
            raise VAEError("images must contain only finite values.")

        if images.min().item() < 0 or images.max().item() > 1:
            raise VAEError("VAE input images must be in [0, 1].")

        mu, logvar = self.encoder(images)
        latent = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(latent)

        return {
            "reconstruction": reconstruction,
            "mu": mu,
            "logvar": logvar,
            "latent": latent,
        }


    def sample(
        self,
        num_samples: int,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Generate images from the standard Gaussian prior on CUDA."""

        if isinstance(num_samples, bool) or not isinstance(num_samples, int):
            raise VAEError("num_samples must be an integer.")
        if num_samples <= 0:
            raise VAEError("num_samples must be positive.")

        resolved_device = resolve_cuda_device(device)

        parameter = next(self.parameters())
        if parameter.device != resolved_device:
            raise RuntimeError(
                "VAE parameters must already reside on the selected CUDA device."
            )

        was_training = self.training

        try:
            self.eval()

            with torch.inference_mode():
                latent = torch.randn(
                    num_samples,
                    self.latent_dim,
                    device=resolved_device,
                )

                return self.decoder(latent)

        finally:
            self.train(was_training)
