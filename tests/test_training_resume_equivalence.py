"""Regression tests proving CPU model computation is prohibited."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from src.deep_learning.training.checkpoint import CheckpointManager
from src.deep_learning.training.controller import TrainingController, TrainingControllerError
from src.deep_learning.training.engine import evaluate, train_one_epoch
from src.deep_learning.training.training_config import TrainingConfig, build_optimizer
from src.utils.experiment import ExperimentRun


class TestCPUModelComputeProhibited(unittest.TestCase):
    def test_controller_rejects_cpu_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = nn.Linear(2, 2)
            config = TrainingConfig(epochs=1)
            optimizer = build_optimizer(model, config)
            run = ExperimentRun.create(root, "cpu-forbidden", {})
            manager = CheckpointManager(run.path / "checkpoints")
            with self.assertRaisesRegex(TrainingControllerError, "CUDA-only"):
                TrainingController(
                    model=model, optimizer=optimizer,
                    criterion=nn.CrossEntropyLoss(), config=config,
                    experiment=run, checkpoint_manager=manager, device="cpu",
                )

    def test_engine_train_and_evaluate_reject_cpu(self):
        model = nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        batch = [(torch.ones(2, 2), torch.zeros(2, dtype=torch.long))]
        with self.assertRaisesRegex(RuntimeError, "CUDA-only"):
            train_one_epoch(model, batch, nn.CrossEntropyLoss(), optimizer, device="cpu")
        with self.assertRaisesRegex(RuntimeError, "CUDA-only"):
            evaluate(model, batch, nn.CrossEntropyLoss(), device="cpu")


if __name__ == "__main__":
    unittest.main()
