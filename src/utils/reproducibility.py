"""Reproducibility utilities for ShiftForge AI.

Deterministic execution is opt-in. Call configure_reproducibility() near the
beginning of a process, before creating models, CUDA tensors, or data workers.
Exact reproducibility is not guaranteed across different hardware, drivers,
CUDA/cuDNN versions, or PyTorch releases.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


class ReproducibilityError(ValueError):
    """Raised when reproducibility settings or manifest paths are invalid."""


def _json_safe(value: Any) -> Any:
    """Convert common Python/config values into JSON-serializable structures."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        # Store paths in a platform-independent JSON representation.
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except (ValueError, TypeError):
            pass
    return repr(value)


def configure_reproducibility(
    seed: int,
    *,
    deterministic: bool = False,
    warn_only: bool = False,
) -> dict[str, Any]:
    """Seed supported RNGs and optionally request deterministic PyTorch ops.

    Args:
        seed: Non-negative integer seed.
        deterministic: If True, request deterministic PyTorch algorithms and
            deterministic cuDNN behavior. If False, deterministic execution is
            not forced and PyTorch deterministic-algorithm mode is disabled.
        warn_only: Passed to torch.use_deterministic_algorithms when available.
            Relevant only when deterministic=True.

    Returns:
        A record of the settings applied and CUDA availability.

    Notes:
        PYTHONHASHSEED is set in the current process environment for child
        processes. Python's own hash randomization is fixed at interpreter
        startup, so changing this variable after startup cannot change hashes
        in the current process.
        For CUDA determinism, CUBLAS_WORKSPACE_CONFIG must be established
        before CUDA context initialization. When deterministic=True, this
        function sets the default before seeding PyTorch or querying CUDA.
        Call this function before CUDA preflight, device selection, CUDA tensor
        creation, model placement, or DataLoader worker creation. If CUDA has
        already been initialized and the variable was not configured, the
        function raises rather than pretending deterministic CUDA is enabled.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ReproducibilityError("seed must be a non-negative integer.")
    if not isinstance(deterministic, bool):
        raise ReproducibilityError("deterministic must be a boolean.")
    if not isinstance(warn_only, bool):
        raise ReproducibilityError("warn_only must be a boolean.")

    # cuBLAS reads this setting during CUDA initialization. It must be set
    # before torch.manual_seed(), CUDA availability checks, or any CUDA work.
    if deterministic:
        cublas_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if cublas_config is None:
            if torch.cuda.is_initialized():
                raise ReproducibilityError(
                    "Deterministic CUDA was requested after CUDA initialization, "
                    "but CUBLAS_WORKSPACE_CONFIG was not set beforehand. Restart "
                    "the process and call configure_reproducibility() before any "
                    "CUDA preflight or CUDA operation."
                )
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        elif cublas_config not in {":4096:8", ":16:8"}:
            raise ReproducibilityError(
                "CUBLAS_WORKSPACE_CONFIG must be ':4096:8' or ':16:8' "
                "when deterministic CUDA is requested."
            )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    else:
        # Do not impose deterministic execution globally by default.
        torch.use_deterministic_algorithms(False)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = False

    return {
        "seed": seed,
        "deterministic": deterministic,
        "warn_only": warn_only if deterministic else False,
        "cuda_available": cuda_available,
        "pythonhashseed_environment": os.environ.get("PYTHONHASHSEED"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def _package_version(distribution_name: str) -> str | None:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_revision(project_root: Path) -> str | None:
    """Return local HEAD revision if this directory is a Git repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() or None
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None


def capture_reproducibility_metadata(
    *,
    seed: int,
    project_root: str | Path,
    config: Mapping[str, Any] | None = None,
    experiment_context: Mapping[str, Any] | None = None,
    deterministic: bool = False,
    warn_only: bool = False,
) -> dict[str, Any]:
    """Capture environment, hardware, seed, config and experiment context.

    This function is read-only with respect to project files and does not
    initialize CUDA intentionally. Call configure_reproducibility() separately
    when applying settings to the current process.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ReproducibilityError("seed must be a non-negative integer.")
    if not isinstance(deterministic, bool) or not isinstance(warn_only, bool):
        raise ReproducibilityError("deterministic and warn_only must be booleans.")

    root = Path(project_root).resolve()
    if not root.is_dir():
        raise ReproducibilityError(f"project_root does not exist: {root}")

    cuda_available = torch.cuda.is_available()
    gpu_records: list[dict[str, Any]] = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            gpu_records.append({
                "index": index,
                "name": properties.name,
                "total_memory_bytes": int(properties.total_memory),
                "compute_capability": (
                    f"{properties.major}.{properties.minor}"
                    if hasattr(properties, "major") and hasattr(properties, "minor")
                    else None
                ),
            })

    config_payload = _json_safe(config) if config is not None else None
    config_json = (
        json.dumps(config_payload, sort_keys=True, separators=(",", ":"))
        if config_payload is not None else None
    )

    return {
        "schema_version": 1,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": {
            "root_name": root.name,
            "git_revision": _git_revision(root),
        },
        "randomness": {
            "seed": seed,
            "deterministic_requested": deterministic,
            "deterministic_warn_only": warn_only if deterministic else False,
            "pythonhashseed_environment": os.environ.get("PYTHONHASHSEED"),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
        "software": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "pytorch": torch.__version__,
            "torchvision": _package_version("torchvision"),
            "numpy": np.__version__,
            "pillow": _package_version("Pillow"),
            "pyyaml": _package_version("PyYAML"),
            "cuda_build": torch.version.cuda,
            "cudnn": (
                torch.backends.cudnn.version()
                if hasattr(torch.backends, "cudnn") else None
            ),
        },
        "hardware": {
            "cpu_logical_cores": os.cpu_count(),
            "cuda_available": cuda_available,
            "gpu_devices": gpu_records,
        },
        "configuration": {
            "snapshot": config_payload,
            "sha256": hashlib.sha256(config_json.encode("utf-8")).hexdigest()
            if config_json is not None else None,
        },
        "experiment_context": _json_safe(experiment_context or {}),
    }


def write_reproducibility_manifest(
    manifest: Mapping[str, Any],
    *,
    project_root: str | Path,
    output_path: str | Path,
) -> Path:
    """Write a JSON manifest atomically, restricting output to project root."""
    root = Path(project_root).resolve()
    if not root.is_dir():
        raise ReproducibilityError(f"project_root does not exist: {root}")

    destination_value = Path(output_path)
    if destination_value.is_absolute():
        raise ReproducibilityError("output_path must be relative to project_root.")

    destination = (root / destination_value).resolve()
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise ReproducibilityError(
            f"Manifest output path escapes project_root: {output_path}"
        ) from exc

    if destination.suffix.lower() != ".json":
        raise ReproducibilityError("Reproducibility manifest must use a .json extension.")

    try:
        serialized = json.dumps(_json_safe(manifest), indent=2, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ReproducibilityError(f"Manifest is not JSON serializable: {exc}") from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        temporary.write_text(serialized + "\n", encoding="utf-8")
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()

    return destination


# ---------------------------------------------------------------------------
# RNG state capture/restore for epoch-boundary checkpoint resumption.
# ---------------------------------------------------------------------------
def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU and (when available) CUDA RNG states.

    The returned structure contains only tensors and primitive containers so
    it can be stored in a ``torch.save`` checkpoint and loaded with
    ``weights_only=True``.
    """
    np_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": str(np_state[0]),
            "keys": np_state[1].astype(np.uint32).tolist(),
            "position": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore RNG states previously returned by :func:`capture_rng_state`."""
    if not isinstance(state, Mapping):
        raise ReproducibilityError("RNG state must be a mapping.")
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    if not required.issubset(state):
        raise ReproducibilityError("RNG state is incomplete.")

    try:
        random.setstate(_tuplify(state["python"]))
        numpy_state = state["numpy"]
        np.random.set_state((
            str(numpy_state["bit_generator"]),
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        ))
        torch.set_rng_state(state["torch_cpu"].cpu())
        cuda_states = state["torch_cuda"]
        if cuda_states:
            if not torch.cuda.is_available():
                raise ReproducibilityError(
                    "Checkpoint contains CUDA RNG state but CUDA is unavailable."
                )
            if len(cuda_states) != torch.cuda.device_count():
                raise ReproducibilityError(
                    "CUDA device count differs from the checkpoint environment."
                )
            torch.cuda.set_rng_state_all(cuda_states)
    except ReproducibilityError:
        raise
    except Exception as exc:
        raise ReproducibilityError(f"Could not restore RNG state: {exc}") from exc


def _tuplify(value: Any) -> Any:
    """Recursively convert lists loaded from safe checkpoints back to tuples."""
    if isinstance(value, (list, tuple)):
        return tuple(_tuplify(item) for item in value)
    return value
