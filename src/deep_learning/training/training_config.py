
"""Training configuration and optimization setup for ShiftForge AI."""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for baseline classifier training."""

    epochs: int = 30
    batch_size: int = 16
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0005
    seed: int = 42
    num_workers: int = 0
    gradient_clip_norm: Optional[float] = None

    def __post_init__(self):
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int):
            raise TypeError("epochs must be an integer.")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive.")

        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise TypeError("batch_size must be an integer.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if isinstance(self.learning_rate, bool) or not isinstance(
            self.learning_rate, (int, float)
        ):
            raise TypeError("learning_rate must be numeric.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if isinstance(self.momentum, bool) or not isinstance(
            self.momentum, (int, float)
        ):
            raise TypeError("momentum must be numeric.")
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum must be in the range [0, 1).")

        if isinstance(self.weight_decay, bool) or not isinstance(
            self.weight_decay, (int, float)
        ):
            raise TypeError("weight_decay must be numeric.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative.")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer.")
        if self.seed < 0:
            raise ValueError("seed cannot be negative.")

        if isinstance(self.num_workers, bool) or not isinstance(
            self.num_workers, int
        ):
            raise TypeError("num_workers must be an integer.")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")

        if self.gradient_clip_norm is not None:
            if isinstance(self.gradient_clip_norm, bool) or not isinstance(
                self.gradient_clip_norm, (int, float)
            ):
                raise TypeError("gradient_clip_norm must be numeric or None.")
            if self.gradient_clip_norm <= 0:
                raise ValueError("gradient_clip_norm must be positive.")


def build_optimizer(
    model: nn.Module,
    config: TrainingConfig,
) -> torch.optim.SGD:
    """Create the baseline SGD optimizer."""

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch nn.Module.")

    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig instance.")

    parameters = [parameter for parameter in model.parameters()
                  if parameter.requires_grad]

    if not parameters:
        raise ValueError("Model has no trainable parameters.")

    return torch.optim.SGD(
        parameters,
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )


def build_criterion() -> nn.Module:
    """Create the multiclass classification loss."""

    return nn.CrossEntropyLoss()
