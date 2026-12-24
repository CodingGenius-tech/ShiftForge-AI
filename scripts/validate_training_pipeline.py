
"""End-to-end synthetic training pipeline integration validation."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.deep_learning.training.checkpoint import CheckpointManager
from src.deep_learning.training.controller import TrainingController
from src.deep_learning.training.training_config import (
    TrainingConfig,
    build_criterion,
    build_optimizer,
)
from src.utils.experiment import ExperimentRun
from src.utils.reproducibility import (
    capture_reproducibility_metadata,
    configure_reproducibility,
)


def _build_synthetic_loader(
    *,
    seed: int,
    samples: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Build a small deterministic synthetic classification loader."""

    data_generator = torch.Generator().manual_seed(seed)

    images = torch.randn(
        samples,
        3,
        8,
        8,
        generator=data_generator,
    )
    labels = torch.randint(
        low=0,
        high=7,
        size=(samples,),
        generator=data_generator,
    )

    dataset = TensorDataset(images, labels)

    loader_generator = torch.Generator().manual_seed(seed + 100)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=loader_generator,
    )


def run_synthetic_training(
    project_root: str | Path,
    *,
    epochs: int = 2,
    seed: int = 42,
) -> dict:
    """Run and verify a complete synthetic training experiment."""

    root = Path(project_root).resolve()

    if not root.is_dir():
        raise ValueError(f"Project root does not exist: {root}")

    # Configure reproducibility before creating the model or tensors.
    reproducibility_settings = configure_reproducibility(
        seed=seed,
        deterministic=True,
    )

    # Fail before creating an experiment if CUDA is unavailable or cannot initialize.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for synthetic model training; CPU fallback is prohibited."
        )
    try:
        cuda_index = torch.cuda.current_device()
        torch.cuda.get_device_name(cuda_index)
    except Exception as exc:
        raise RuntimeError(
            "CUDA initialization failed; synthetic training was not started."
        ) from exc
    device = torch.device("cuda", cuda_index)

    config = TrainingConfig(
        epochs=epochs,
        batch_size=8,
        learning_rate=0.01,
        momentum=0.9,
        weight_decay=0.0005,
        seed=seed,
        num_workers=0,
    )

    config_snapshot = {
        "training": asdict(config),
        "experiment_type": "synthetic_integration_validation",
        "dataset": "generated_tensor_dataset",
        "target_test_used": False,
        "model_compute_device": str(device),
    }

    manifest = capture_reproducibility_metadata(
        seed=seed,
        project_root=root,
        config=config_snapshot,
        experiment_context={
            "purpose": "training_pipeline_integration",
            "synthetic_data_only": True,
            "target_test_used": False,
        },
        deterministic=True,
    )

    manifest["applied_settings"] = reproducibility_settings

    train_loader = _build_synthetic_loader(
        seed=seed,
        samples=32,
        batch_size=config.batch_size,
        shuffle=True,
    )

    validation_loader = _build_synthetic_loader(
        seed=seed + 1,
        samples=16,
        batch_size=config.batch_size,
        shuffle=False,
    )

    # Lightweight model: intentionally not the PACS ResNet-18.
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 8 * 8, 7),
    )

    model = model.to(device)
    optimizer = build_optimizer(model, config)
    criterion = build_criterion().to(device)

    experiment = ExperimentRun.create(
        project_root=root,
        experiment_name="synthetic-training-integration",
        config=config_snapshot,
        run_name="end-to-end-smoke-test",
        reproducibility_manifest=manifest,
    )

    checkpoint_manager = CheckpointManager(
        checkpoint_dir=experiment.path / "checkpoints",
        best_metric="loss",
        mode="min",
    )

    controller = TrainingController(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        config=config,
        experiment=experiment,
        checkpoint_manager=checkpoint_manager,
        device=device,
    )

    # Only synthetic training and validation loaders are passed.
    result = controller.fit(
        train_loader=train_loader,
        validation_loader=validation_loader,
    )

    # Verify the experiment lifecycle.
    metadata_path = experiment.path / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert metadata["status"] == "completed"
    assert result["epochs_completed"] == epochs
    assert len(result["history"]) == epochs

    # Verify both checkpoint artifacts.
    last_checkpoint = experiment.path / "checkpoints" / "last.pt"
    best_checkpoint = experiment.path / "checkpoints" / "best.pt"

    assert last_checkpoint.is_file(), "last.pt was not created."
    assert best_checkpoint.is_file(), "best.pt was not created."

    # Verify that the best checkpoint can be loaded.
    restored_model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 8 * 8, 7),
    ).to(device)

    checkpoint_result = checkpoint_manager.load(
        best_checkpoint,
        model=restored_model,
        map_location=device,
    )

    assert isinstance(checkpoint_result["epoch"], int)

    # Verify structured metrics and lifecycle logs.
    metrics_path = experiment.path / "logs" / "metrics.jsonl"
    events_path = experiment.path / "logs" / "events.jsonl"

    metric_records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    event_records = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(metric_records) == epochs
    assert any(
        event["event"] == "training_started"
        for event in event_records
    )
    assert any(
        event["event"] == "training_completed"
        for event in event_records
    )

    assert (
        experiment.path / "reproducibility_snapshot.json"
    ).is_file()

    return {
        **result,
        "run_id": experiment.run_id,
        "run_path": experiment.relative_path,
        "last_checkpoint": str(last_checkpoint.relative_to(root)),
        "best_checkpoint": str(best_checkpoint.relative_to(root)),
        "metric_records": len(metric_records),
        "event_records": len(event_records),
        "checkpoint_reload_epoch": checkpoint_result["epoch"],
        "device": str(device),
        "synthetic_data_only": True,
        "target_test_used": False,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    result = run_synthetic_training(project_root)

    print("\n" + "=" * 60)
    print("SHIFTFORGE AI — TRAINING PIPELINE VALIDATION")
    print("=" * 60)

    for key, value in result.items():
        if key != "history":
            print(f"{key}: {value}")

    print("\nEpoch history:")
    for record in result["history"]:
        print(record)

    print("\nRESULT: PASSED")
    print("Synthetic training pipeline integration is working.")
    print("=" * 60)


if __name__ == "__main__":
    main()
