"""Configuration loading and validation utilities for ShiftForge AI.

All configured paths are interpreted relative to the project root.
This module does not create directories or start experiments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigurationError(ValueError):
    """Raised when a project configuration is missing or invalid."""


def load_yaml_file(file_path: str | Path) -> dict[str, Any]:
    """Load a YAML file and require a mapping at its top level."""
    path = Path(file_path)
    if not path.is_file():
        raise ConfigurationError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigurationError(
            f"Top-level YAML content must be a mapping: {path}"
        )
    return data


def resolve_project_path(project_root: str | Path, configured_path: str) -> Path:
    """Resolve a relative path and reject absolute paths or root escapes."""
    if not isinstance(configured_path, str) or not configured_path.strip():
        raise ConfigurationError("Configured paths must be non-empty strings.")

    candidate = Path(configured_path)
    if candidate.is_absolute():
        raise ConfigurationError(
            f"Absolute paths are not allowed in project configuration: {configured_path}"
        )

    root = Path(project_root).resolve()
    resolved = (root / candidate).resolve()

    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ConfigurationError(
            f"Configured path escapes the project root: {configured_path}"
        ) from exc

    return resolved


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"'{name}' must be a mapping.")
    return value


def _require_non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"'{name}' must be a non-empty string.")
    return value


def _validate_paths_config(paths_config: dict[str, Any]) -> dict[str, Path]:
    """Validate and resolve all declared paths in paths.yaml."""
    project_root_value = _require_non_empty_string(
        paths_config.get("project_root"), "project_root"
    )
    # The project root is supplied by the caller; paths.yaml's "." is a
    # declaration that the repository root is the path base.
    if Path(project_root_value).is_absolute():
        raise ConfigurationError("'project_root' must be project-relative.")

    resolved: dict[str, Path] = {}

    def walk(value: Any, prefix: str = "") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                next_prefix = f"{prefix}.{key}" if prefix else str(key)
                walk(child, next_prefix)
        elif isinstance(value, str):
            # Keep YAML values as strings; resolve and contain them centrally.
            resolved[prefix] = value
        elif value is not None:
            raise ConfigurationError(
                f"Unsupported value in paths.yaml at '{prefix}': {value!r}"
            )

    walk(paths_config)
    return resolved


def _validate_pacs_config(
    pacs_config: dict[str, Any],
    project_root: Path,
    require_dataset_files: bool,
) -> dict[str, Path]:
    dataset = _require_mapping(pacs_config.get("dataset"), "dataset")

    if dataset.get("id") != "PACS":
        raise ConfigurationError("dataset.id must be 'PACS'.")

    domains = dataset.get("domains")
    expected_domains = {"art_painting", "cartoon", "photo", "sketch"}
    if not isinstance(domains, list) or set(domains) != expected_domains:
        raise ConfigurationError(
            "PACS domains must contain art_painting, cartoon, photo, and sketch."
        )
    if len(domains) != 4:
        raise ConfigurationError("PACS domains must be unique.")

    classes = dataset.get("classes")
    expected_classes = {
        "dog", "elephant", "giraffe", "guitar", "horse", "house", "person"
    }
    if not isinstance(classes, list) or set(classes) != expected_classes:
        raise ConfigurationError("PACS classes must contain the seven audited classes.")
    if len(classes) != 7:
        raise ConfigurationError("PACS classes must be unique.")

    image = _require_mapping(dataset.get("image"), "dataset.image")
    if image.get("expected_width") != 227 or image.get("expected_height") != 227:
        raise ConfigurationError("PACS expected image dimensions must be 227 x 227.")
    if image.get("channels") != 3:
        raise ConfigurationError("PACS image channels must be 3.")
    extensions = image.get("accepted_extensions")
    if not isinstance(extensions, list) or not {".jpg", ".jpeg", ".png"}.issubset(set(extensions)):
        raise ConfigurationError("PACS accepted_extensions must include .jpg, .jpeg, and .png.")

    split_policy = _require_mapping(
        dataset.get("split_policy"), "dataset.split_policy"
    )
    if split_policy.get("source") != "official_split_files":
        raise ConfigurationError("PACS split source must be official_split_files.")
    if split_policy.get("held_out_evaluation_reference") != "test":
        raise ConfigurationError("PACS held-out evaluation reference must be 'test'.")
    if split_policy.get("preserve_official_split_files") is not True:
        raise ConfigurationError("Official PACS split files must be preserved.")

    resolved: dict[str, Path] = {}
    for key in ("root", "image_root", "official_split_directory"):
        relative = _require_non_empty_string(dataset.get(key), f"dataset.{key}")
        resolved[key] = resolve_project_path(project_root, relative)

    metadata = _require_mapping(dataset.get("metadata"), "dataset.metadata")
    for key in (
        "dataset_manifest",
        "split_manifest",
        "dataset_summary",
        "split_summary",
    ):
        relative = _require_non_empty_string(metadata.get(key), f"dataset.metadata.{key}")
        resolved[f"metadata.{key}"] = resolve_project_path(project_root, relative)

    if require_dataset_files:
        for key in ("root", "image_root", "official_split_directory"):
            if not resolved[key].exists():
                raise ConfigurationError(
                    f"Required PACS directory does not exist ({key}): {resolved[key]}"
                )
        for key in (
            "metadata.dataset_manifest",
            "metadata.split_manifest",
            "metadata.dataset_summary",
            "metadata.split_summary",
        ):
            if not resolved[key].is_file():
                raise ConfigurationError(
                    f"Required PACS metadata file does not exist ({key}): {resolved[key]}"
                )

    return resolved


def _validate_compute_config(compute_config: dict[str, Any]) -> None:
    environment = _require_mapping(compute_config.get("environment"), "environment")
    python = _require_mapping(environment.get("python"), "environment.python")
    deep_learning = _require_mapping(
        environment.get("deep_learning"), "environment.deep_learning"
    )
    hardware = _require_mapping(compute_config.get("hardware"), "hardware")
    gpu = _require_mapping(hardware.get("gpu"), "hardware.gpu")
    execution = _require_mapping(compute_config.get("execution"), "execution")

    for value, name in (
        (environment.get("operating_system"), "environment.operating_system"),
        (python.get("version"), "environment.python.version"),
        (deep_learning.get("framework"), "environment.deep_learning.framework"),
        (deep_learning.get("torch_version"), "environment.deep_learning.torch_version"),
        (gpu.get("name"), "hardware.gpu.name"),
        (execution.get("device_policy"), "execution.device_policy"),
    ):
        _require_non_empty_string(value, name)

    if not isinstance(hardware.get("system_ram_gb"), (int, float)):
        raise ConfigurationError("hardware.system_ram_gb must be numeric.")
    if not isinstance(gpu.get("vram_gb"), (int, float)):
        raise ConfigurationError("hardware.gpu.vram_gb must be numeric.")

    # ShiftForge model training, validation/evaluation, and inference are
    # CUDA-only. Reject contradictory configuration instead of permitting a
    # CPU fallback that the training engine itself does not support.
    if execution.get("device_policy") != "cuda_required":
        raise ConfigurationError(
            "execution.device_policy must be 'cuda_required' for ShiftForge."
        )
    if execution.get("cpu_fallback_allowed") is not False:
        raise ConfigurationError(
            "execution.cpu_fallback_allowed must be false; CPU fallback is prohibited."
        )


def load_project_configs(
    project_root: str | Path,
    *,
    require_dataset_files: bool = True,
) -> dict[str, Any]:
    """Load and validate the initial ShiftForge project configuration set.

    Args:
        project_root: Root directory of the SHIFTFORGE_AI repository.
        require_dataset_files: If True, require audited PACS directories and
            metadata manifests/summaries to exist. Set False for isolated tests
            or configuration-only inspection.

    Returns:
        A dictionary containing the project root, raw configurations,
        and safely resolved project paths.
    """
    root = Path(project_root).resolve()
    if not root.is_dir():
        raise ConfigurationError(f"Project root does not exist: {root}")

    paths_config = load_yaml_file(root / "configs" / "paths.yaml")
    pacs_config = load_yaml_file(root / "configs" / "dataset" / "pacs.yaml")
    compute_config = load_yaml_file(root / "configs" / "compute" / "local_gpu.yaml")

    declared_paths = _validate_paths_config(paths_config)
    resolved_paths = {
        key: resolve_project_path(root, value)
        for key, value in declared_paths.items()
        if key != "project_root"
    }

    pacs_paths = _validate_pacs_config(
        pacs_config, root, require_dataset_files=require_dataset_files
    )
    _validate_compute_config(compute_config)

    return {
        "project_root": root,
        "paths": paths_config,
        "pacs": pacs_config,
        "compute": compute_config,
        "resolved_paths": resolved_paths,
        "pacs_paths": pacs_paths,
    }


def load_pacs_resnet18_experiment_config(
    project_root: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate the PACS ResNet-18 LODO experiment configuration."""
    root = Path(project_root).resolve()
    path = (
        Path(config_path)
        if config_path is not None
        else root / "configs" / "experiments" / "resnet18_pacs.yaml"
    )
    if not path.is_absolute():
        path = root / path
    config = load_yaml_file(path)

    experiment = _require_mapping(config.get("experiment"), "experiment")
    model = _require_mapping(config.get("model"), "model")
    training = _require_mapping(config.get("training"), "training")
    data = _require_mapping(config.get("data"), "data")
    reproducibility = _require_mapping(
        config.get("reproducibility"), "reproducibility"
    )
    evaluation = _require_mapping(config.get("evaluation"), "evaluation")

    if experiment.get("name") != "pacs-resnet18-lodo":
        raise ConfigurationError("experiment.name must be 'pacs-resnet18-lodo'.")
    if model.get("architecture") != "resnet18":
        raise ConfigurationError("model.architecture must be 'resnet18'.")
    if not isinstance(model.get("pretrained"), bool):
        raise ConfigurationError("model.pretrained must be a boolean.")
    if model.get("num_classes") != 7:
        raise ConfigurationError("model.num_classes must be 7 for PACS.")

    int_fields = {"epochs", "batch_size", "seed", "num_workers"}
    for key in int_fields:
        value = training.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigurationError(f"training.{key} must be an integer.")
    if training["epochs"] <= 0 or training["batch_size"] <= 0:
        raise ConfigurationError("training.epochs and batch_size must be positive.")
    if training["seed"] < 0 or training["num_workers"] < 0:
        raise ConfigurationError("training.seed and num_workers cannot be negative.")
    for key in ("learning_rate", "momentum", "weight_decay"):
        value = training.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigurationError(f"training.{key} must be numeric.")
    if training["learning_rate"] <= 0:
        raise ConfigurationError("training.learning_rate must be positive.")
    if not 0 <= training["momentum"] < 1 or training["weight_decay"] < 0:
        raise ConfigurationError("training momentum/weight_decay is out of range.")
    clip = training.get("gradient_clip_norm")
    if clip is not None and (isinstance(clip, bool) or not isinstance(clip, (int, float)) or clip <= 0):
        raise ConfigurationError("training.gradient_clip_norm must be positive or null.")

    image_size = data.get("image_size")
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
        raise ConfigurationError("data.image_size must be a positive integer.")
    for key in ("pin_memory", "persistent_workers"):
        if not isinstance(data.get(key), bool):
            raise ConfigurationError(f"data.{key} must be a boolean.")
    if data["persistent_workers"] and training["num_workers"] == 0:
        raise ConfigurationError("persistent_workers requires num_workers > 0.")

    for key in ("deterministic", "warn_only"):
        if not isinstance(reproducibility.get(key), bool):
            raise ConfigurationError(f"reproducibility.{key} must be a boolean.")

    if evaluation.get("target_test_after_training_only") is not True:
        raise ConfigurationError("Target test must be evaluated only after training.")
    if not isinstance(evaluation.get("protocol_verified"), bool):
        raise ConfigurationError("evaluation.protocol_verified must be a boolean.")
    if evaluation.get("protocol_verified") and not evaluation.get("protocol_reference"):
        raise ConfigurationError(
            "A protocol_reference is required when protocol_verified is true."
        )

    return config

def load_vae_config(
    project_root: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate the ShiftForge convolutional VAE configuration."""

    root = Path(project_root).resolve()

    if not root.is_dir():
        raise ConfigurationError(f"Project root does not exist: {root}")

    path = (
        Path(config_path)
        if config_path is not None
        else Path("configs/models/vae.yaml")
    )

    if not path.is_absolute():
        path = root / path

    config = load_yaml_file(path)

    model = _require_mapping(config.get("model"), "model")
    encoder = _require_mapping(model.get("encoder"), "model.encoder")
    decoder = _require_mapping(model.get("decoder"), "model.decoder")
    latent = _require_mapping(config.get("latent"), "latent")
    parameterization = _require_mapping(
        latent.get("parameterization"), "latent.parameterization"
    )
    loss = _require_mapping(config.get("loss"), "loss")
    reconstruction = _require_mapping(
        loss.get("reconstruction"), "loss.reconstruction"
    )
    kl_divergence = _require_mapping(
        loss.get("kl_divergence"), "loss.kl_divergence"
    )
    data = _require_mapping(config.get("data"), "data")
    compute = _require_mapping(config.get("compute"), "compute")
    conditioning = _require_mapping(
        config.get("conditioning"), "conditioning"
    )

    if model.get("name") != "convolutional_vae":
        raise ConfigurationError(
            "model.name must be 'convolutional_vae'."
        )

    if model.get("type") != "unconditional":
        raise ConfigurationError(
            "model.type must be 'unconditional' for this implementation."
        )

    for key in ("input_channels", "image_size", "latent_dim"):
        value = model.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigurationError(
                f"model.{key} must be a positive integer."
            )

    if model["input_channels"] != 3:
        raise ConfigurationError("model.input_channels must be 3.")

    if model["image_size"] != 224 or model["image_size"] % 32 != 0:
        raise ConfigurationError(
            "model.image_size must be 224 and divisible by 32."
        )

    if model["latent_dim"] != 128:
        raise ConfigurationError(
            "model.latent_dim must be 128 for the initial implementation."
        )

    expected_encoder_channels = [32, 64, 96, 128, 128]
    expected_decoder_channels = [128, 128, 96, 64, 32, 3]

    if encoder.get("channels") != expected_encoder_channels:
        raise ConfigurationError(
            "model.encoder.channels do not match the implemented VAE."
        )

    if encoder.get("downsampling_stages") != 5:
        raise ConfigurationError(
            "model.encoder.downsampling_stages must be 5."
        )

    if encoder.get("activation") != "leaky_relu":
        raise ConfigurationError(
            "model.encoder.activation must be 'leaky_relu'."
        )

    if encoder.get("negative_slope") != 0.2:
        raise ConfigurationError(
            "model.encoder.negative_slope must be 0.2."
        )

    if encoder.get("normalization") != "batch_norm":
        raise ConfigurationError(
            "model.encoder.normalization must be 'batch_norm'."
        )

    if decoder.get("channels") != expected_decoder_channels:
        raise ConfigurationError(
            "model.decoder.channels do not match the implemented VAE."
        )

    if decoder.get("upsampling_stages") != 5:
        raise ConfigurationError(
            "model.decoder.upsampling_stages must be 5."
        )

    if decoder.get("activation") != "relu":
        raise ConfigurationError(
            "model.decoder.activation must be 'relu'."
        )

    if decoder.get("normalization") != "batch_norm":
        raise ConfigurationError(
            "model.decoder.normalization must be 'batch_norm'."
        )

    if decoder.get("output_activation") != "sigmoid":
        raise ConfigurationError(
            "model.decoder.output_activation must be 'sigmoid'."
        )

    if latent.get("distribution") != "diagonal_gaussian":
        raise ConfigurationError(
            "latent.distribution must be 'diagonal_gaussian'."
        )

    if latent.get("prior") != "standard_normal":
        raise ConfigurationError(
            "latent.prior must be 'standard_normal'."
        )

    if parameterization.get("mean") != "mu":
        raise ConfigurationError(
            "latent.parameterization.mean must be 'mu'."
        )

    if parameterization.get("log_variance") != "logvar":
        raise ConfigurationError(
            "latent.parameterization.log_variance must be 'logvar'."
        )

    if latent.get("reparameterization") is not True:
        raise ConfigurationError(
            "latent.reparameterization must be true."
        )

    if loss.get("name") != "beta_vae":
        raise ConfigurationError("loss.name must be 'beta_vae'.")

    if reconstruction.get("type") != "mse":
        raise ConfigurationError(
            "loss.reconstruction.type must be 'mse'."
        )

    expected_reduction = "sum_per_sample_then_batch_mean"

    if reconstruction.get("reduction") != expected_reduction:
        raise ConfigurationError(
            "Unsupported reconstruction loss reduction."
        )

    if kl_divergence.get("type") != "gaussian_kl":
        raise ConfigurationError(
            "loss.kl_divergence.type must be 'gaussian_kl'."
        )

    if kl_divergence.get("reduction") != expected_reduction:
        raise ConfigurationError(
            "Unsupported KL divergence reduction."
        )

    beta = loss.get("beta")
    if (
        isinstance(beta, bool)
        or not isinstance(beta, (int, float))
        or not float("-inf") < beta < float("inf")
        or beta < 0
    ):
        raise ConfigurationError(
            "loss.beta must be finite and non-negative."
        )

    if data.get("dataset") != "PACS":
        raise ConfigurationError("data.dataset must be 'PACS'.")

    if data.get("image_range") != [0.0, 1.0]:
        raise ConfigurationError(
            "data.image_range must be [0.0, 1.0]."
        )

    if data.get("color_channels") != "RGB":
        raise ConfigurationError(
            "data.color_channels must be 'RGB'."
        )

    if data.get("classifier_normalization_shared") is not False:
        raise ConfigurationError(
            "VAE must not share classifier normalization."
        )

    if compute.get("device") != "cuda":
        raise ConfigurationError("compute.device must be 'cuda'.")

    if compute.get("allow_cpu_fallback") is not False:
        raise ConfigurationError(
            "CPU fallback is prohibited for VAE computation."
        )

    if compute.get("precision") != "float32":
        raise ConfigurationError(
            "Initial VAE precision must be 'float32'."
        )

    if conditioning.get("enabled") is not False:
        raise ConfigurationError(
            "Class conditioning is not implemented in this VAE."
        )

    if conditioning.get("future_extension") != "class_conditional":
        raise ConfigurationError(
            "conditioning.future_extension must be 'class_conditional'."
        )

    if conditioning.get("num_classes") != 7:
        raise ConfigurationError(
            "conditioning.num_classes must be 7 for PACS."
        )

    return config
