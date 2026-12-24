"""Configuration loading and validation for VAE PACS experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import math
import yaml

from src.utils.config import ConfigurationError


SUPPORTED_DOMAINS = ("art_painting", "cartoon", "photo", "sketch")
_REQUIRED_TOP_LEVEL = ("experiment", "training", "optimizer", "data", "reproducibility")


def load_vae_experiment_config(
    project_root: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate the VAE PACS LODO experiment configuration.

    Paths are resolved relative to project_root. This function only reads
    configuration; it does not create output directories or initialize CUDA.
    """
    root = Path(project_root).resolve()
    if not root.is_dir():
        raise ConfigurationError(f"Project root does not exist: {root}")

    path = Path(config_path) if config_path is not None else Path(
        "configs/experiments/vae_pacs_lodo.yaml"
    )
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise ConfigurationError(f"VAE experiment configuration not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid VAE experiment YAML: {exc}") from exc

    if not isinstance(config, dict):
        raise ConfigurationError("VAE experiment configuration must be a mapping.")

    for key in _REQUIRED_TOP_LEVEL:
        if not isinstance(config.get(key), dict):
            raise ConfigurationError(f"'{key}' must be a mapping.")

    experiment = config["experiment"]
    training = config["training"]
    optimizer = config["optimizer"]
    data = config["data"]
    reproducibility = config["reproducibility"]

    if experiment.get("name") != "vae-pacs-lodo":
        raise ConfigurationError("experiment.name must be 'vae-pacs-lodo'.")

    domains = experiment.get("held_out_domains")
    if not isinstance(domains, list) or not domains:
        raise ConfigurationError("experiment.held_out_domains must be a non-empty list.")
    if any(not isinstance(domain, str) for domain in domains):
        raise ConfigurationError("Every held-out domain must be a string.")
    if len(domains) != len(set(domains)):
        raise ConfigurationError("experiment.held_out_domains must not contain duplicates.")
    if set(domains) != set(SUPPORTED_DOMAINS):
        raise ConfigurationError(
            "experiment.held_out_domains must contain all four audited PACS domains."
        )

    for key in ("epochs", "batch_size", "seed"):
        value = training.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigurationError(f"training.{key} must be an integer.")
    if training["epochs"] <= 0 or training["batch_size"] <= 0:
        raise ConfigurationError("training.epochs and training.batch_size must be positive.")
    if training["seed"] < 0:
        raise ConfigurationError("training.seed cannot be negative.")

    clip = training.get("gradient_clip_norm")
    if clip is not None and (
        isinstance(clip, bool)
        or not isinstance(clip, (int, float))
        or not math.isfinite(float(clip))
        or clip <= 0
    ):
        raise ConfigurationError("training.gradient_clip_norm must be positive or null.")

    if optimizer.get("name") != "adam":
        raise ConfigurationError("optimizer.name must be 'adam' for this initial experiment.")
    for key in ("learning_rate", "weight_decay"):
        value = optimizer.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ConfigurationError(f"optimizer.{key} must be a finite number.")
    if optimizer["learning_rate"] <= 0 or optimizer["weight_decay"] < 0:
        raise ConfigurationError("Optimizer learning_rate must be positive and weight_decay non-negative.")

    for key in ("num_workers", "prefetch_factor"):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigurationError(f"data.{key} must be an integer.")
    if data["num_workers"] < 0 or data["prefetch_factor"] <= 0:
        raise ConfigurationError("data.num_workers must be non-negative and prefetch_factor positive.")

    for key in ("pin_memory", "persistent_workers"):
        if not isinstance(data.get(key), bool):
            raise ConfigurationError(f"data.{key} must be a boolean.")
    if data["persistent_workers"] and data["num_workers"] == 0:
        raise ConfigurationError("persistent_workers requires data.num_workers > 0.")

    for key in ("deterministic", "warn_only"):
        if not isinstance(reproducibility.get(key), bool):
            raise ConfigurationError(f"reproducibility.{key} must be a boolean.")
    if reproducibility["warn_only"] and not reproducibility["deterministic"]:
        raise ConfigurationError("warn_only is meaningful only when deterministic is true.")

    return config
