
"""Tests for ShiftForge VAE configuration loading and validation."""

from pathlib import Path
import tempfile
import unittest

import yaml

from src.utils.config import (
    ConfigurationError,
    load_vae_config,
)


class TestVAEConfig(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

        config_directory = self.root / "configs" / "models"
        config_directory.mkdir(parents=True)

        source = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "models"
            / "vae.yaml"
        )

        self.config = yaml.safe_load(
            source.read_text(encoding="utf-8")
        )

        self.config_path = config_directory / "vae.yaml"
        self._write_config()

    def tearDown(self):
        self.temporary.cleanup()

    def _write_config(self):
        self.config_path.write_text(
            yaml.safe_dump(self.config, sort_keys=False),
            encoding="utf-8",
        )

    def test_loads_valid_vae_config(self):
        config = load_vae_config(self.root)

        self.assertEqual(
            config["model"]["name"],
            "convolutional_vae",
        )
        self.assertEqual(config["model"]["image_size"], 224)
        self.assertEqual(config["model"]["latent_dim"], 128)
        self.assertEqual(config["loss"]["beta"], 1.0)

    def test_returns_expected_compute_policy(self):
        config = load_vae_config(self.root)

        self.assertEqual(config["compute"]["device"], "cuda")
        self.assertIs(
            config["compute"]["allow_cpu_fallback"],
            False,
        )

    def test_rejects_wrong_model_type(self):
        self.config["model"]["type"] = "conditional"
        self._write_config()

        with self.assertRaises(ConfigurationError):
            load_vae_config(self.root)

    def test_rejects_invalid_image_size(self):
        self.config["model"]["image_size"] = 128
        self._write_config()

        with self.assertRaises(ConfigurationError):
            load_vae_config(self.root)

    def test_rejects_invalid_latent_dimension(self):
        self.config["model"]["latent_dim"] = 64
        self._write_config()

        with self.assertRaises(ConfigurationError):
            load_vae_config(self.root)

    def test_rejects_encoder_channel_mismatch(self):
        self.config["model"]["encoder"]["channels"] = [
            32, 64, 96, 128
        ]
        self._write_config()

        with self.assertRaises(ConfigurationError):
            load_vae_config(self.root)

    def test_rejects_decoder_output_channel_mismatch(self):
        self.config["model"]["decoder"]["channels"][-1] = 1
        self._write_config()

        with self.assertRaises(ConfigurationError):
            load_vae_config(self.root)

    def test_rejects_invalid_beta(self):
        self.config["loss"]["beta"] = -1.0
        self._write_config()

        with self.assertRaises(ConfigurationError):
            load_vae_config(self.root)

    def test_rejects_cpu_fallback(self):
        self.config["compute"]["allow_cpu_fallback"] = True
        self._write_config()

        with self.assertRaises(ConfigurationError):
            load_vae_config(self.root)

    def test_rejects_non_cuda_device(self):
        self.config["compute"]["device"] = "cpu"
        self._write_config()

        with self.assertRaises(ConfigurationError):
            load_vae_config(self.root)

    def test_rejects_enabled_conditioning(self):
        self.config["conditioning"]["enabled"] = True
        self._write_config()

        with self.assertRaises(ConfigurationError):
            load_vae_config(self.root)


if __name__ == "__main__":
    unittest.main()
