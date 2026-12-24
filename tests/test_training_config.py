
"""Tests for ShiftForge AI training configuration and setup."""

import unittest

import torch
import torch.nn as nn

from src.deep_learning.backbones.resnet18 import build_resnet18
from src.deep_learning.training.training_config import (
    TrainingConfig,
    build_optimizer,
    build_criterion,
)


class TestTrainingConfig(unittest.TestCase):

    def test_default_configuration(self):
        config = TrainingConfig()

        self.assertEqual(config.epochs, 30)
        self.assertEqual(config.batch_size, 16)
        self.assertEqual(config.learning_rate, 0.01)
        self.assertEqual(config.momentum, 0.9)
        self.assertEqual(config.weight_decay, 0.0005)
        self.assertEqual(config.seed, 42)
        self.assertEqual(config.num_workers, 0)
        self.assertIsNone(config.gradient_clip_norm)

    def test_configuration_is_immutable(self):
        config = TrainingConfig()

        with self.assertRaises(AttributeError):
            config.epochs = 50

    def test_invalid_epochs(self):
        with self.assertRaises(ValueError):
            TrainingConfig(epochs=0)

        with self.assertRaises(TypeError):
            TrainingConfig(epochs=2.5)

    def test_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            TrainingConfig(batch_size=0)

        with self.assertRaises(TypeError):
            TrainingConfig(batch_size=True)

    def test_invalid_learning_rate(self):
        with self.assertRaises(ValueError):
            TrainingConfig(learning_rate=0)

        with self.assertRaises(ValueError):
            TrainingConfig(learning_rate=-0.1)

    def test_invalid_momentum(self):
        with self.assertRaises(ValueError):
            TrainingConfig(momentum=1.0)

        with self.assertRaises(ValueError):
            TrainingConfig(momentum=-0.1)

    def test_invalid_weight_decay(self):
        with self.assertRaises(ValueError):
            TrainingConfig(weight_decay=-0.1)

    def test_invalid_seed_and_workers(self):
        with self.assertRaises(ValueError):
            TrainingConfig(seed=-1)

        with self.assertRaises(ValueError):
            TrainingConfig(num_workers=-1)

    def test_invalid_gradient_clip_norm(self):
        with self.assertRaises(ValueError):
            TrainingConfig(gradient_clip_norm=0)

    def test_optimizer_creation(self):
        model = build_resnet18()
        config = TrainingConfig()

        optimizer = build_optimizer(model, config)

        self.assertIsInstance(optimizer, torch.optim.SGD)
        self.assertAlmostEqual(
            optimizer.param_groups[0]["lr"],
            config.learning_rate,
        )
        self.assertAlmostEqual(
            optimizer.param_groups[0]["momentum"],
            config.momentum,
        )
        self.assertAlmostEqual(
            optimizer.param_groups[0]["weight_decay"],
            config.weight_decay,
        )

    def test_optimizer_uses_trainable_parameters(self):
        model = build_resnet18()

        for parameter in model.parameters():
            parameter.requires_grad = False

        model.fc.weight.requires_grad = True
        model.fc.bias.requires_grad = True

        optimizer = build_optimizer(model, TrainingConfig())

        optimized_parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]

        self.assertEqual(len(optimized_parameters), 2)

    def test_optimizer_rejects_model_without_trainable_parameters(self):
        model = build_resnet18()

        for parameter in model.parameters():
            parameter.requires_grad = False

        with self.assertRaises(ValueError):
            build_optimizer(model, TrainingConfig())

    def test_optimizer_rejects_invalid_inputs(self):
        with self.assertRaises(TypeError):
            build_optimizer("not a model", TrainingConfig())

        with self.assertRaises(TypeError):
            build_optimizer(build_resnet18(), {})

    def test_cross_entropy_criterion(self):
        criterion = build_criterion()

        self.assertIsInstance(criterion, nn.CrossEntropyLoss)

        logits = torch.randn(4, 7)
        labels = torch.tensor([0, 1, 2, 3])

        loss = criterion(logits, labels)

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main()
