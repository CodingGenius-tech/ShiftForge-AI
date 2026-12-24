"""Factory functions for constructing ShiftForge VAE components."""

from __future__ import annotations

import math
from typing import Any

import torch

from src.generative.vae.loss import VAELoss
from src.generative.vae.model import ConvolutionalVAE
from src.utils.config import ConfigurationError


def build_vae_components(
    config: dict[str, Any],
) -> tuple[ConvolutionalVAE, VAELoss]:
    """Build a VAE model and loss from a validated VAE configuration."""

    if not isinstance(config, dict):
        raise ConfigurationError("VAE config must be a dictionary.")

    model_config = config.get("model")
    loss_config = config.get("loss")

    if not isinstance(model_config, dict):
        raise ConfigurationError("Validated model configuration is required.")

    if not isinstance(loss_config, dict):
        raise ConfigurationError("Validated loss configuration is required.")

    if model_config.get("name") != "convolutional_vae":
        raise ConfigurationError("Unsupported VAE model configuration.")

    if loss_config.get("name") != "beta_vae":
        raise ConfigurationError("Unsupported VAE loss configuration.")

    model = ConvolutionalVAE(
        input_channels=model_config["input_channels"],
        image_size=model_config["image_size"],
        latent_dim=model_config["latent_dim"],
    )

    criterion = VAELoss(beta=loss_config["beta"])

    return model, criterion


def build_vae_optimizer(
    model: ConvolutionalVAE,
    experiment_config: dict[str, Any],
) -> torch.optim.Optimizer:
    """Build the configured optimizer for a VAE model.

    Optimizer construction is infrastructure-only: this function does not
    move the model, execute a forward pass, or perform training.
    """

    if not isinstance(model, ConvolutionalVAE):
        raise ConfigurationError("A ConvolutionalVAE model is required.")

    if not isinstance(experiment_config, dict):
        raise ConfigurationError("VAE experiment config must be a dictionary.")

    optimizer_config = experiment_config.get("optimizer")
    if not isinstance(optimizer_config, dict):
        raise ConfigurationError("VAE optimizer configuration is required.")

    optimizer_name = optimizer_config.get("name")
    if optimizer_name != "adam":
        raise ConfigurationError("Only the Adam optimizer is supported for VAE training.")

    learning_rate = optimizer_config.get("learning_rate")
    weight_decay = optimizer_config.get("weight_decay")

    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or learning_rate <= 0
    ):
        raise ConfigurationError("Adam learning_rate must be a finite positive number.")

    if (
        isinstance(weight_decay, bool)
        or not isinstance(weight_decay, (int, float))
        or not math.isfinite(float(weight_decay))
        or weight_decay < 0
    ):
        raise ConfigurationError("Adam weight_decay must be a finite non-negative number.")

    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise ConfigurationError("VAE model has no trainable parameters.")

    return torch.optim.Adam(
        trainable_parameters,
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
