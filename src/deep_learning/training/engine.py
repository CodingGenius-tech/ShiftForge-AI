"""CUDA-only training and evaluation engines for ShiftForge AI."""
from typing import Dict, Optional

import torch
import torch.nn as nn


def resolve_cuda_device(device: Optional[torch.device | str] = None) -> torch.device:
    """Resolve and initialize a CUDA device; never fall back to CPU."""
    if device is not None:
        requested = torch.device(device)
        if requested.type != "cuda":
            raise RuntimeError(
                f"ShiftForge model computation is CUDA-only; received device={requested}."
            )
    else:
        requested = torch.device("cuda")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for ShiftForge model computation, but CUDA is unavailable. "
            "Execution stopped; CPU fallback is prohibited."
        )

    try:
        current_index = torch.cuda.current_device()
        index = requested.index if requested.index is not None else current_index
        if index < 0 or index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested CUDA device index {index} is unavailable.")
        # Force CUDA context/device initialization now, so failures stop before compute.
        torch.cuda.get_device_name(index)
        return torch.device("cuda", index)
    except Exception as exc:
        raise RuntimeError(
            "CUDA initialization failed. ShiftForge will not fall back to CPU."
        ) from exc


def _resolve_device(
    model: nn.Module,
    device: Optional[torch.device] = None,
) -> torch.device:
    """Resolve the mandatory CUDA execution device."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch nn.Module.")
    return resolve_cuda_device(device)


def _unpack_batch(batch):
    """Extract image and label tensors from a DataLoader batch."""
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("Each batch must contain images and labels.")
    images, labels = batch[0], batch[1]
    if not isinstance(images, torch.Tensor):
        raise TypeError("Batch images must be a PyTorch tensor.")
    if not isinstance(labels, torch.Tensor):
        raise TypeError("Batch labels must be a PyTorch tensor.")
    if images.ndim < 2:
        raise ValueError("Batch images must include a batch dimension.")
    if labels.ndim != 1:
        raise ValueError("Batch labels must have shape (batch_size,).")
    if images.shape[0] == 0:
        raise ValueError("Empty batches are not supported.")
    if images.shape[0] != labels.shape[0]:
        raise ValueError("Image and label batch sizes do not match.")
    return images, labels


def _validate_loss(loss: torch.Tensor) -> None:
    """Ensure the criterion returns a finite scalar loss."""
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
        raise ValueError("Criterion must return a scalar tensor.")
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite loss encountered.")


def _move_and_validate_modules(model, criterion, device):
    model.to(device)
    criterion.to(device)
    model_devices = {p.device for p in model.parameters()}
    if not model_devices or model_devices != {device}:
        raise RuntimeError("All model parameters must reside on the selected CUDA device.")
    criterion_devices = {p.device for p in criterion.parameters()}
    if criterion_devices and criterion_devices != {device}:
        raise RuntimeError("All criterion parameters must reside on the selected CUDA device.")


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: Optional[torch.device] = None,
    gradient_clip_norm: Optional[float] = None,
) -> Dict[str, float]:
    """Train one epoch exclusively on CUDA."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch nn.Module.")
    if not isinstance(criterion, nn.Module):
        raise TypeError("criterion must be a PyTorch nn.Module.")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a PyTorch optimizer.")
    if gradient_clip_norm is not None:
        if isinstance(gradient_clip_norm, bool) or not isinstance(
            gradient_clip_norm, (int, float)
        ):
            raise TypeError("gradient_clip_norm must be numeric or None.")
        if gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive.")

    resolved_device = _resolve_device(model, device)
    _move_and_validate_modules(model, criterion, resolved_device)

    optimizer_parameters = [
        p for group in optimizer.param_groups for p in group["params"]
    ]
    if not optimizer_parameters or any(p.device != resolved_device for p in optimizer_parameters):
        raise RuntimeError("Optimizer parameters must reside on the selected CUDA device.")

    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in dataloader:
        images, labels = _unpack_batch(batch)
        images = images.to(resolved_device, non_blocking=True)
        labels = labels.to(device=resolved_device, dtype=torch.long, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        if outputs.ndim != 2 or outputs.shape[0] != labels.shape[0]:
            raise ValueError("Model outputs must have shape (batch_size, num_classes).")
        loss = criterion(outputs, labels)
        _validate_loss(loss)
        loss.backward()
        if gradient_clip_norm is not None:
            trainable_parameters = [
                p for p in model.parameters() if p.requires_grad and p.grad is not None
            ]
            if trainable_parameters:
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters, max_norm=float(gradient_clip_norm)
                )
        optimizer.step()
        batch_size = labels.shape[0]
        total_loss += loss.detach().item() * batch_size
        total_correct += (outputs.detach().argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training dataloader produced no samples.")
    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "samples": total_samples,
    }


def evaluate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Evaluate exclusively on CUDA without updating model parameters."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch nn.Module.")
    if not isinstance(criterion, nn.Module):
        raise TypeError("criterion must be a PyTorch nn.Module.")

    resolved_device = _resolve_device(model, device)
    _move_and_validate_modules(model, criterion, resolved_device)
    previous_training_mode = model.training
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    try:
        with torch.inference_mode():
            for batch in dataloader:
                images, labels = _unpack_batch(batch)
                images = images.to(resolved_device, non_blocking=True)
                labels = labels.to(
                    device=resolved_device, dtype=torch.long, non_blocking=True
                )
                outputs = model(images)
                if outputs.ndim != 2 or outputs.shape[0] != labels.shape[0]:
                    raise ValueError(
                        "Model outputs must have shape (batch_size, num_classes)."
                    )
                loss = criterion(outputs, labels)
                _validate_loss(loss)
                batch_size = labels.shape[0]
                total_loss += loss.item() * batch_size
                total_correct += (outputs.argmax(dim=1) == labels).sum().item()
                total_samples += batch_size
    finally:
        model.train(previous_training_mode)

    if total_samples == 0:
        raise ValueError("Evaluation dataloader produced no samples.")
    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "samples": total_samples,
    }
