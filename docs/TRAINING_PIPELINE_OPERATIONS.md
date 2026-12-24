# ShiftForge AI — Training Pipeline Operations (GPU-only policy)

**Mandatory execution policy:** All model training, validation/evaluation, and model inference must execute on a CUDA GPU. CPU execution is not an allowed fallback.

CPU remains permitted for data preparation, image decoding, DataLoader worker processes, file I/O, configuration, logging, checkpoint serialization, and infrastructure-only tests that do not perform model training/evaluation/inference.

## 1. Implementation boundary

- `src/deep_learning/backbones/resnet18.py` — ResNet-18 model factory.
- `src/deep_learning/training/training_config.py` — immutable `TrainingConfig`, optimizer and criterion factories.
- `src/deep_learning/training/engine.py` — one-epoch training and evaluation.
- `src/deep_learning/training/checkpoint.py` — atomic `last.pt` / `best.pt` persistence.
- `src/deep_learning/training/controller.py` — training orchestration, validation, logging, checkpointing and resume.
- `src/utils/experiment.py` — experiment lifecycle and recovery.
- `src/utils/reproducibility.py` — RNG capture and restore.
- `src/data/pacs_dataset.py` and `src/data/pacs_dataloader.py` — PACS data pipeline.

The training infrastructure is composed through Python APIs. Do not assume a supported one-command training CLI exists unless one is implemented and verified in the current checkout.

## 2. Environment activation and CUDA preflight

PowerShell:

```powershell
Set-Location "<PROJECT_ROOT>"
.\.venv\Scripts\Activate.ps1
```

For deterministic CUDA runs, set the cuBLAS workspace configuration in the shell **before starting Python**:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
```

The reproducibility utility also sets `:4096:8` automatically when deterministic mode is requested, provided CUDA has not already been initialized. The PowerShell setting is an additional safeguard for entry points that perform CUDA preflight before calling the utility.

Check Python, PyTorch, CUDA and GPU:

```powershell
python --version
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
```

A training process must fail before creating/starting a training run if CUDA is unavailable:

```python
import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "ShiftForge AI requires CUDA for model training. "
        "CPU training fallback is disabled."
    )

device = torch.device("cuda:0")
print("Training device:", device)
print("GPU:", torch.cuda.get_device_name(device))
```

Do not write `torch.device("cuda" if torch.cuda.is_available() else "cpu")` in training code. That pattern silently enables the prohibited CPU fallback.

## 3. GPU-only training workflow

The following is an orchestration template. It assumes that `train_loader` and `validation_loader` have already been constructed using the approved dataset pipeline. DataLoader workers and CPU-side image decoding may use CPU; the model computations must run on CUDA.

```python
from dataclasses import asdict
from pathlib import Path

import torch

from src.utils.reproducibility import configure_reproducibility
from src.deep_learning.backbones.resnet18 import build_resnet18
from src.deep_learning.training.training_config import (
    TrainingConfig,
    build_optimizer,
    build_criterion,
)
from src.deep_learning.training.checkpoint import CheckpointManager
from src.deep_learning.training.controller import TrainingController
from src.utils.experiment import ExperimentRun

# Must run before CUDA availability checks, device selection, or CUDA tensors.
configure_reproducibility(seed=42, deterministic=True)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required. CPU training is disabled.")

device = torch.device("cuda:0")
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Build these from the approved dataset/split pipeline.
# train_loader = ...
# validation_loader = ...

config = TrainingConfig(
    epochs=30,
    batch_size=16,
    learning_rate=0.01,
    momentum=0.9,
    weight_decay=0.0005,
    seed=42,
    num_workers=0,
)

model = build_resnet18(num_classes=7, pretrained=False).to(device)
optimizer = build_optimizer(model, config)
criterion = build_criterion().to(device)

experiment = ExperimentRun.create(
    project_root=PROJECT_ROOT,
    experiment_name="resnet18_baseline",
    config=asdict(config),
)

checkpoint_manager = CheckpointManager(
    experiment.path / "checkpoints",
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

result = controller.fit(train_loader, validation_loader)
```

The controller and lower-level training/evaluation engine must independently reject a CPU device. The example above includes a preflight check, but runtime enforcement must live in the implementation too.

## 4. Device placement requirements

For every training/evaluation/inference path:

- CUDA availability must be checked before work begins.
- The model must be on the selected CUDA device.
- Each input batch must be transferred to that CUDA device before the forward pass.
- Labels/targets must be transferred to that CUDA device before loss calculation.
- Loss computation, backward pass, and optimizer update must execute on CUDA.
- Evaluation and inference must execute on CUDA.
- No automatic CPU fallback is permitted if CUDA initialization or allocation fails. Surface the error and stop.

CPU is allowed for dataset indexing, image decoding/transforms that are intentionally CPU-side, DataLoader workers, logs, checkpoint file I/O and configuration.

## 5. Experiment output layout

Runs are created beneath `outputs/experiments/<experiment-slug>/<run-id>/`:

```text
outputs/
└── experiments/
    └── <experiment-slug>/
        └── <run-id>/
            ├── run_metadata.json
            ├── config_snapshot.json
            ├── reproducibility_snapshot.json   # optional
            ├── logs/
            │   ├── metrics.jsonl
            │   └── events.jsonl
            ├── checkpoints/
            │   ├── last.pt
            │   └── best.pt
            ├── artifacts/
            └── evaluation/
```

The reproducibility snapshot is optional. The presence of an `evaluation` directory does not mean evaluation has been performed. For deterministic CUDA runs, `configure_reproducibility(..., deterministic=True)` must be called before CUDA preflight or any CUDA initialization; it configures `CUBLAS_WORKSPACE_CONFIG` first and rejects late setup when the variable was not established beforehand.

## 6. Training, checkpoints and resume

`TrainingController.fit(train_loader, validation_loader, resume_from=None)` accepts training and validation loaders only. A held-out target-test loader must not be passed to the training controller.

At each completed epoch, the controller trains, evaluates on source validation data, logs metrics and saves `last.pt`; `best.pt` tracks the best source-validation loss. Checkpoints are atomic and resume is at completed-epoch boundaries.

Resume must:
- use an interrupted run;
- use the latest `last.pt` checkpoint;
- restore model, optimizer, optional scheduler, RNG, history and DataLoader generator state;
- run on CUDA only;
- retain the exact-resume limitation `num_workers=0` for the config and both loaders.

Move/recreate the model on the intended CUDA device before optimizer-state restoration, following the verified controller resume path. Never change device to CPU to work around a CUDA resume error.

## 7. Explicit recovery after abrupt crash

Only recover after independently verifying that the original process has stopped and is no longer writing to the run directory.

```python
run.recover_after_crash(
    confirm_process_stopped=True,
    reason="Verified that the original Python training process has stopped.",
)
```

Then reopen the interrupted run and resume from `checkpoints/last.pt`. Do not infer a crash from age alone. Recovery does not repair missing/corrupt checkpoints and does not detect concurrent writers automatically.

## 8. Verification

Infrastructure-only CPU unit tests may test configuration validation, path handling, logging, serialization, and other non-model-compute behavior. They must not be treated as evidence that CPU model training is supported.

All tests that actually exercise model training, model evaluation, inference, optimizer updates, or training resume must execute on CUDA. If CUDA is unavailable, those tests should be explicitly skipped with a clear reason or fail according to the project's CI policy; they must never silently run the model workload on CPU.

Run the full suite:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Before accepting the suite, inspect its output and confirm that model-compute tests ran on CUDA, and that any skipped CUDA tests are clearly reported. A historical pass count does not prove that the current GPU-only policy is enforced.

## 9. Troubleshooting

### CUDA unavailable
Stop. Verify the NVIDIA driver, CUDA-enabled PyTorch installation, virtual environment, and `torch.cuda.is_available()`. Do not retry on CPU.

### CUDA out-of-memory
Reduce batch size, use appropriate mixed precision where validated, or use gradient accumulation. Do not switch to CPU.

### Resume device mismatch
Verify that the model is moved to CUDA before optimizer state restoration. Re-run the CUDA resume-equivalence test. Do not work around the issue by using CPU.

### Run remains `running` after crash
Verify the original process has stopped, then use explicit crash recovery. Never infer staleness from timestamp alone.

## 10. Research guardrails

- For deterministic CUDA execution, configure `CUBLAS_WORKSPACE_CONFIG` before CUDA initialization; do not disable deterministic algorithms to work around cuBLAS errors.
- This document does not authorize PACS model training.
- The PACS audit found each domain's official `test` split equals `train ∪ crossval`; it is not an independent target test subset.
- Do not use held-out target train/crossval data for training, model selection, tuning, or feedback.
- Do not claim independent unseen-target generalization from the current PACS split arrangement.
- Do not fabricate metrics, results, citations, or novelty claims.
- Training defaults are not claimed to be optimal hyperparameters.
- No Git staging, commit, push, or cloud action is part of this task.
