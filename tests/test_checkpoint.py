
"""Tests for ShiftForge AI checkpoint management."""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from src.deep_learning.training.checkpoint import (
    CheckpointManager,
    CheckpointError,
)


class TestCheckpointManager(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.checkpoint_dir = Path(self.temp_dir.name) / "checkpoints"

        torch.manual_seed(42)

        self.model = nn.Linear(4, 3)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=0.05,
            momentum=0.9,
        )

        self.manager = CheckpointManager(self.checkpoint_dir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_last_creates_checkpoint(self):
        path = self.manager.save_last(
            self.model,
            self.optimizer,
            epoch=1,
            metrics={"loss": 0.8, "accuracy": 0.6},
        )

        self.assertTrue(path.is_file())
        self.assertEqual(path.name, "last.pt")

    def test_load_restores_model_parameters(self):
        path = self.manager.save_last(
            self.model,
            self.optimizer,
            epoch=2,
            metrics={"loss": 0.5},
        )

        expected = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.add_(10)

        result = self.manager.load(path, self.model)

        for saved, restored in zip(expected, self.model.parameters()):
            self.assertTrue(torch.equal(saved, restored))

        self.assertEqual(result["epoch"], 2)
        self.assertEqual(result["metrics"]["loss"], 0.5)

    def test_load_restores_optimizer_state(self):
        inputs = torch.randn(3, 4)
        targets = torch.randn(3, 3)

        loss = nn.MSELoss()(self.model(inputs), targets)
        loss.backward()
        self.optimizer.step()

        path = self.manager.save_last(
            self.model,
            self.optimizer,
            epoch=1,
            metrics={"loss": float(loss.item())},
        )

        new_model = nn.Linear(4, 3)
        new_optimizer = torch.optim.SGD(
            new_model.parameters(),
            lr=0.5,
            momentum=0.0,
        )

        self.manager.load(path, new_model, new_optimizer)

        self.assertEqual(
            new_optimizer.param_groups[0]["lr"],
            self.optimizer.param_groups[0]["lr"],
        )
        self.assertEqual(
            new_optimizer.param_groups[0]["momentum"],
            self.optimizer.param_groups[0]["momentum"],
        )
        self.assertTrue(new_optimizer.state)

    def test_save_best_creates_first_checkpoint(self):
        path = self.manager.save_best(
            self.model,
            self.optimizer,
            epoch=1,
            metrics={"loss": 0.8},
        )

        self.assertIsNotNone(path)
        self.assertTrue(path.is_file())
        self.assertEqual(path.name, "best.pt")

    def test_save_best_only_when_metric_improves(self):
        first = self.manager.save_best(
            self.model,
            self.optimizer,
            epoch=1,
            metrics={"loss": 0.8},
        )

        second = self.manager.save_best(
            self.model,
            self.optimizer,
            epoch=2,
            metrics={"loss": 0.9},
        )

        third = self.manager.save_best(
            self.model,
            self.optimizer,
            epoch=3,
            metrics={"loss": 0.5},
        )

        self.assertIsNotNone(first)
        self.assertIsNone(second)
        self.assertIsNotNone(third)
        self.assertEqual(self.manager.best_value, 0.5)

    def test_max_mode_tracks_higher_metric(self):
        manager = CheckpointManager(
            self.checkpoint_dir,
            best_metric="accuracy",
            mode="max",
        )

        manager.save_best(
            self.model,
            self.optimizer,
            epoch=1,
            metrics={"accuracy": 0.6},
        )

        rejected = manager.save_best(
            self.model,
            self.optimizer,
            epoch=2,
            metrics={"accuracy": 0.5},
        )

        accepted = manager.save_best(
            self.model,
            self.optimizer,
            epoch=3,
            metrics={"accuracy": 0.8},
        )

        self.assertIsNone(rejected)
        self.assertIsNotNone(accepted)
        self.assertEqual(manager.best_value, 0.8)

    def test_best_metric_must_be_present(self):
        with self.assertRaises(ValueError):
            self.manager.save_best(
                self.model,
                self.optimizer,
                epoch=1,
                metrics={"accuracy": 0.6},
            )

    def test_missing_checkpoint_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            self.manager.load(
                self.checkpoint_dir / "missing.pt",
                self.model,
            )

    def test_invalid_epoch_is_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.save_last(
                self.model,
                self.optimizer,
                epoch=-1,
                metrics={"loss": 0.5},
            )

    def test_non_finite_metrics_are_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.save_last(
                self.model,
                self.optimizer,
                epoch=1,
                metrics={"loss": float("nan")},
            )

    def test_invalid_metric_type_is_rejected(self):
        with self.assertRaises(TypeError):
            self.manager.save_last(
                self.model,
                self.optimizer,
                epoch=1,
                metrics={"loss": "not numeric"},
            )

    def test_invalid_manager_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            CheckpointManager(self.checkpoint_dir, mode="invalid")

    def test_checkpoint_without_optimizer_state(self):
        path = self.manager.save_last(
            self.model,
            None,
            epoch=1,
            metrics={"loss": 0.5},
        )

        new_model = nn.Linear(4, 3)
        new_optimizer = torch.optim.SGD(
            new_model.parameters(),
            lr=0.05,
        )

        with self.assertRaises(CheckpointError):
            self.manager.load(path, new_model, new_optimizer)

    def test_corrupted_checkpoint_is_rejected(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / "corrupted.pt"
        path.write_bytes(b"not a valid checkpoint")

        with self.assertRaises(CheckpointError):
            self.manager.load(path, self.model)

    def test_atomic_save_leaves_no_temporary_file(self):
        self.manager.save_last(
            self.model,
            self.optimizer,
            epoch=1,
            metrics={"loss": 0.5},
        )

        temporary_files = list(
            self.checkpoint_dir.glob(".last.pt.*.tmp")
        )

        self.assertEqual(temporary_files, [])


if __name__ == "__main__":
    unittest.main()
