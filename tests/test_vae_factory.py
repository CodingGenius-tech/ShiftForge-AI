
"""Tests for constructing VAE components from configuration."""

from pathlib import Path
import unittest

from src.generative.vae.factory import build_vae_components
from src.generative.vae.loss import VAELoss
from src.generative.vae.model import ConvolutionalVAE
from src.utils.config import load_vae_config


class TestVAEFactory(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        project_root = Path(__file__).resolve().parents[1]
        cls.config = load_vae_config(project_root)

    def test_builds_vae_model(self):
        model, _ = build_vae_components(self.config)

        self.assertIsInstance(model, ConvolutionalVAE)

    def test_builds_vae_loss(self):
        _, criterion = build_vae_components(self.config)

        self.assertIsInstance(criterion, VAELoss)

    def test_model_uses_configured_dimensions(self):
        model, _ = build_vae_components(self.config)

        self.assertEqual(model.input_channels, 3)
        self.assertEqual(model.image_size, 224)
        self.assertEqual(model.latent_dim, 128)

    def test_loss_uses_configured_beta(self):
        _, criterion = build_vae_components(self.config)

        self.assertEqual(criterion.beta, 1.0)

    def test_rejects_non_dictionary_config(self):
        with self.assertRaises(ValueError):
            build_vae_components(None)

    def test_rejects_unsupported_model(self):
        invalid_config = {
            **self.config,
            "model": {
                **self.config["model"],
                "name": "unsupported_model",
            },
        }

        with self.assertRaises(ValueError):
            build_vae_components(invalid_config)

    def test_rejects_unsupported_loss(self):
        invalid_config = {
            **self.config,
            "loss": {
                **self.config["loss"],
                "name": "unsupported_loss",
            },
        }

        with self.assertRaises(ValueError):
            build_vae_components(invalid_config)


if __name__ == "__main__":
    unittest.main()
