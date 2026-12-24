"""Tests for VAE component and optimizer factory functions."""

import unittest

import torch

from src.generative.vae.factory import build_vae_optimizer
from src.generative.vae.model import ConvolutionalVAE
from src.utils.config import ConfigurationError


class TestBuildVAEOptimizer(unittest.TestCase):
    def setUp(self):
        self.model = ConvolutionalVAE(
            input_channels=3,
            image_size=224,
            latent_dim=128,
        )
        self.config = {
            "optimizer": {
                "name": "adam",
                "learning_rate": 1e-4,
                "weight_decay": 0.0,
            }
        }

    def test_builds_adam_with_configured_hyperparameters(self):
        optimizer = build_vae_optimizer(self.model, self.config)
        self.assertIsInstance(optimizer, torch.optim.Adam)
        self.assertAlmostEqual(optimizer.defaults["lr"], 1e-4)
        self.assertAlmostEqual(optimizer.defaults["weight_decay"], 0.0)

    def test_includes_all_trainable_parameters(self):
        optimizer = build_vae_optimizer(self.model, self.config)
        optimizer_parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        expected = [
            parameter for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        self.assertEqual(len(optimizer_parameters), len(expected))
        self.assertEqual(
            {id(parameter) for parameter in optimizer_parameters},
            {id(parameter) for parameter in expected},
        )

    def test_excludes_frozen_parameters(self):
        frozen_parameter = next(self.model.parameters())
        frozen_parameter.requires_grad_(False)

        optimizer = build_vae_optimizer(self.model, self.config)
        optimizer_parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        self.assertNotIn(
            id(frozen_parameter),
            {id(parameter) for parameter in optimizer_parameters},
        )

    def test_rejects_wrong_model_type(self):
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(torch.nn.Linear(2, 2), self.config)

    def test_rejects_non_dictionary_experiment_config(self):
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(self.model, None)

    def test_rejects_missing_optimizer_config(self):
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(self.model, {})

    def test_rejects_unsupported_optimizer(self):
        config = {"optimizer": {**self.config["optimizer"], "name": "sgd"}}
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(self.model, config)

    def test_rejects_zero_learning_rate(self):
        config = {"optimizer": {**self.config["optimizer"], "learning_rate": 0}}
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(self.model, config)

    def test_rejects_non_finite_learning_rate(self):
        config = {"optimizer": {**self.config["optimizer"], "learning_rate": float("nan")}}
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(self.model, config)

    def test_rejects_boolean_learning_rate(self):
        config = {"optimizer": {**self.config["optimizer"], "learning_rate": True}}
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(self.model, config)

    def test_rejects_negative_weight_decay(self):
        config = {"optimizer": {**self.config["optimizer"], "weight_decay": -0.1}}
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(self.model, config)

    def test_rejects_non_finite_weight_decay(self):
        config = {"optimizer": {**self.config["optimizer"], "weight_decay": float("inf")}}
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(self.model, config)

    def test_rejects_boolean_weight_decay(self):
        config = {"optimizer": {**self.config["optimizer"], "weight_decay": False}}
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(self.model, config)

    def test_rejects_model_without_trainable_parameters(self):
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        with self.assertRaises(ConfigurationError):
            build_vae_optimizer(self.model, self.config)


if __name__ == "__main__":
    unittest.main()
