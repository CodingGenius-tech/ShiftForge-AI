
"""Tests for ShiftForge AI training and evaluation engines."""

import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.deep_learning.training.engine import train_one_epoch, evaluate


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for model-compute tests")
class TestTrainingEngine(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 3),
        )

        self.device = torch.device("cuda", torch.cuda.current_device())
        self.model = self.model.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=0.05,
            momentum=0.9,
        )

        self.images = torch.randn(12, 1, 2, 2)
        self.labels = torch.randint(0, 3, (12,))

        self.loader = DataLoader(
            TensorDataset(self.images, self.labels),
            batch_size=4,
            shuffle=False,
        )

    def test_training_returns_expected_metrics(self):
        metrics = train_one_epoch(
            self.model,
            self.loader,
            self.criterion,
            self.optimizer,
            device=self.device,
        )

        self.assertEqual(metrics["samples"], 12)
        self.assertGreaterEqual(metrics["loss"], 0)
        self.assertGreaterEqual(metrics["accuracy"], 0)
        self.assertLessEqual(metrics["accuracy"], 1)

    def test_training_updates_model_parameters(self):
        before = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

        train_one_epoch(
            self.model,
            self.loader,
            self.criterion,
            self.optimizer,
            device=self.device,
        )

        changed = any(
            not torch.equal(old, new.detach())
            for old, new in zip(before, self.model.parameters())
        )

        self.assertTrue(changed)

    def test_gradient_clipping_is_supported(self):
        metrics = train_one_epoch(
            self.model,
            self.loader,
            self.criterion,
            self.optimizer,
            device=self.device,
            gradient_clip_norm=1.0,
        )

        self.assertEqual(metrics["samples"], 12)

    def test_evaluation_does_not_update_parameters(self):
        before = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

        evaluate(
            self.model,
            self.loader,
            self.criterion,
            device=self.device,
        )

        for old, new in zip(before, self.model.parameters()):
            self.assertTrue(torch.equal(old, new.detach()))

    def test_evaluation_restores_training_mode(self):
        self.model.train()

        evaluate(
            self.model,
            self.loader,
            self.criterion,
            device=self.device,
        )

        self.assertTrue(self.model.training)

    def test_evaluation_preserves_eval_mode(self):
        self.model.eval()

        evaluate(
            self.model,
            self.loader,
            self.criterion,
            device=self.device,
        )

        self.assertFalse(self.model.training)

    def test_evaluation_returns_expected_metrics(self):
        metrics = evaluate(
            self.model,
            self.loader,
            self.criterion,
            device=self.device,
        )

        self.assertEqual(metrics["samples"], 12)
        self.assertGreaterEqual(metrics["loss"], 0)
        self.assertGreaterEqual(metrics["accuracy"], 0)
        self.assertLessEqual(metrics["accuracy"], 1)

    def test_empty_training_loader_is_rejected(self):
        empty_dataset = TensorDataset(
            torch.empty(0, 1, 2, 2),
            torch.empty(0, dtype=torch.long),
        )
        empty_loader = DataLoader(empty_dataset, batch_size=4)

        with self.assertRaises(ValueError):
            train_one_epoch(
                self.model,
                empty_loader,
                self.criterion,
                self.optimizer,
                device=self.device,
            )

    def test_empty_evaluation_loader_is_rejected(self):
        empty_dataset = TensorDataset(
            torch.empty(0, 1, 2, 2),
            torch.empty(0, dtype=torch.long),
        )
        empty_loader = DataLoader(empty_dataset, batch_size=4)

        with self.assertRaises(ValueError):
            evaluate(
                self.model,
                empty_loader,
                self.criterion,
                device=self.device,
            )

    def test_invalid_gradient_clip_norm_is_rejected(self):
        with self.assertRaises(ValueError):
            train_one_epoch(
                self.model,
                self.loader,
                self.criterion,
                self.optimizer,
                gradient_clip_norm=0,
            )

    def test_invalid_model_is_rejected(self):
        with self.assertRaises(TypeError):
            train_one_epoch(
                "not a model",
                self.loader,
                self.criterion,
                self.optimizer,
            )

    def test_invalid_criterion_is_rejected(self):
        with self.assertRaises(TypeError):
            evaluate(
                self.model,
                self.loader,
                "not a criterion",
            )


if __name__ == "__main__":
    unittest.main()


class TestTrainingEngineRejectsCPU(unittest.TestCase):
    def test_train_rejects_cpu_before_model_computation(self):
        model = nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loader = DataLoader(
            TensorDataset(torch.ones(2, 2), torch.zeros(2, dtype=torch.long)),
            batch_size=2,
        )
        with self.assertRaisesRegex(RuntimeError, "CUDA-only"):
            train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer, device="cpu")

    def test_evaluate_rejects_cpu_before_model_computation(self):
        model = nn.Linear(2, 2)
        loader = DataLoader(
            TensorDataset(torch.ones(2, 2), torch.zeros(2, dtype=torch.long)),
            batch_size=2,
        )
        with self.assertRaisesRegex(RuntimeError, "CUDA-only"):
            evaluate(model, loader, nn.CrossEntropyLoss(), device="cpu")
