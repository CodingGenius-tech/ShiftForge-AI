"""CUDA-only memory and execution preflight for the ShiftForge VAE."""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Sequence

import torch

from src.deep_learning.training.engine import resolve_cuda_device
from src.generative.vae.factory import build_vae_components, build_vae_optimizer
from src.utils.config import load_vae_config


class VAEPreflightError(RuntimeError):
    """Raised when VAE GPU preflight configuration is invalid."""


def _validate_batch_sizes(batch_sizes: Sequence[int]) -> tuple[int, ...]:
    if isinstance(batch_sizes, (str, bytes)):
        raise VAEPreflightError("batch_sizes must be a sequence of integers.")
    try:
        values = tuple(batch_sizes)
    except TypeError as exc:
        raise VAEPreflightError(
            "batch_sizes must be a sequence of integers."
        ) from exc
    if not values:
        raise VAEPreflightError("At least one batch size is required.")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise VAEPreflightError(
                "Every batch size must be a positive integer."
            )
    if tuple(sorted(set(values))) != values:
        raise VAEPreflightError(
            "Batch sizes must be unique and in strictly increasing order."
        )
    return values


def _bytes_to_mib(value: int) -> float:
    return round(value / (1024 ** 2), 2)


def run_vae_gpu_preflight(
    project_root: str | Path,
    *,
    batch_sizes: Sequence[int] = (1, 2, 4),
    learning_rate: float = 1e-4,
    weight_decay: float = 0.0,
) -> dict:
    """Run synthetic forward/backward/optimizer tests on CUDA.

    This function does not train on PACS, save checkpoints, or use CPU
    fallback. It performs optimizer steps only on temporary synthetic data.
    """

    batch_sizes = _validate_batch_sizes(batch_sizes)
    for value, name, allow_zero in (
        (learning_rate, "learning_rate", False),
        (weight_decay, "weight_decay", True),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or (value < 0 if allow_zero else value <= 0)
        ):
            qualifier = "non-negative" if allow_zero else "positive"
            raise VAEPreflightError(
                f"{name} must be finite and {qualifier}."
            )

    root = Path(project_root).resolve()
    config = load_vae_config(root)
    compute_config = config.get("compute", {})
    if compute_config.get("device") != "cuda":
        raise VAEPreflightError("VAE preflight requires compute.device='cuda'.")
    if compute_config.get("allow_cpu_fallback") is not False:
        raise VAEPreflightError(
            "VAE preflight requires allow_cpu_fallback=false."
        )
    if compute_config.get("precision") != "float32":
        raise VAEPreflightError("This preflight currently supports float32 only.")

    # CUDA initialization must succeed before model computation.
    device = resolve_cuda_device("cuda")
    device_index = device.index
    device_name = torch.cuda.get_device_name(device_index)
    total_memory = torch.cuda.get_device_properties(device_index).total_memory
    free_memory, total_memory_runtime = torch.cuda.mem_get_info(device)

    model, criterion = build_vae_components(config)
    model = model.to(device)
    criterion = criterion.to(device)
    model.train()
    optimizer = build_vae_optimizer(
        model,
        {
            "optimizer": {
                "name": "adam",
                "learning_rate": float(learning_rate),
                "weight_decay": float(weight_decay),
            }
        },
    )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    image_size = config["model"]["image_size"]
    input_channels = config["model"]["input_channels"]
    results = []
    stopped_on_oom = False

    try:
        for batch_size in batch_sizes:
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            free_before, _ = torch.cuda.mem_get_info(device)
            torch.cuda.reset_peak_memory_stats(device)
            try:
                images = torch.rand(
                    batch_size,
                    input_channels,
                    image_size,
                    image_size,
                    device=device,
                    dtype=torch.float32,
                )
                outputs = model(images)
                losses = criterion(
                    reconstruction=outputs["reconstruction"],
                    target=images,
                    mu=outputs["mu"],
                    logvar=outputs["logvar"],
                )
                losses["total_loss"].backward()
                optimizer.step()
                torch.cuda.synchronize(device)

                results.append({
                    "batch_size": batch_size,
                    "status": "passed",
                    "total_loss": float(losses["total_loss"].detach().item()),
                    "reconstruction_loss": float(
                        losses["reconstruction_loss"].detach().item()
                    ),
                    "kl_loss": float(losses["kl_loss"].detach().item()),
                    "peak_allocated_mib": _bytes_to_mib(
                        torch.cuda.max_memory_allocated(device)
                    ),
                    "peak_reserved_mib": _bytes_to_mib(
                        torch.cuda.max_memory_reserved(device)
                    ),
                    "free_before_mib": _bytes_to_mib(free_before),
                    "free_after_mib": _bytes_to_mib(
                        torch.cuda.mem_get_info(device)[0]
                    ),
                })
                del images, outputs, losses
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                results.append({
                    "batch_size": batch_size,
                    "status": "out_of_memory",
                })
                stopped_on_oom = True
                break
            finally:
                optimizer.zero_grad(set_to_none=True)
    finally:
        del optimizer, criterion, model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

    passed_sizes = [
        item["batch_size"] for item in results if item["status"] == "passed"
    ]
    return {
        "status": "stopped_on_oom" if stopped_on_oom else "completed",
        "device": str(device),
        "gpu_name": device_name,
        "total_vram_mib": _bytes_to_mib(total_memory),
        "runtime_total_vram_mib": _bytes_to_mib(total_memory_runtime),
        "initial_free_vram_mib": _bytes_to_mib(free_memory),
        "parameter_count": parameter_count,
        "precision": "float32",
        "image_shape": [input_channels, image_size, image_size],
        "tested_batch_sizes": list(batch_sizes),
        "passed_batch_sizes": passed_sizes,
        "largest_passed_batch_size": max(passed_sizes) if passed_sizes else None,
        "results": results,
        "training_performed": False,
        "synthetic_optimizer_steps_performed": bool(passed_sizes),
        "pacs_data_accessed": False,
        "checkpoint_saved": False,
        "cpu_fallback_used": False,
    }
