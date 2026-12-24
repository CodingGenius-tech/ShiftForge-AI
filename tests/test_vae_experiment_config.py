"""Tests for VAE PACS experiment configuration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from src.generative.vae.experiment_config import load_vae_experiment_config
from src.utils.config import ConfigurationError


BASE_CONFIG = {
    "experiment": {
        "name": "vae-pacs-lodo",
        "held_out_domains": ["art_painting", "cartoon", "photo", "sketch"],
    },
    "training": {
        "epochs": 50,
        "batch_size": 4,
        "seed": 42,
        "gradient_clip_norm": None,
    },
    "optimizer": {"name": "adam", "learning_rate": 0.0001, "weight_decay": 0.0},
    "data": {
        "num_workers": 0,
        "pin_memory": True,
        "persistent_workers": False,
        "prefetch_factor": 2,
    },
    "reproducibility": {"deterministic": True, "warn_only": False},
}


class TestVAEExperimentConfig(unittest.TestCase):
    def _load(self, config):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        path = root / "vae.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return load_vae_experiment_config(root, path)

    def test_loads_valid_config(self):
        loaded = self._load(BASE_CONFIG)
        self.assertEqual(loaded["training"]["batch_size"], 4)
        self.assertEqual(loaded["optimizer"]["name"], "adam")

    def test_rejects_unknown_experiment_name(self):
        config = yaml.safe_load(yaml.safe_dump(BASE_CONFIG))
        config["experiment"]["name"] = "other"
        with self.assertRaises(ConfigurationError):
            self._load(config)

    def test_rejects_missing_pacs_domain(self):
        config = yaml.safe_load(yaml.safe_dump(BASE_CONFIG))
        config["experiment"]["held_out_domains"].remove("sketch")
        with self.assertRaises(ConfigurationError):
            self._load(config)

    def test_rejects_duplicate_domains(self):
        config = yaml.safe_load(yaml.safe_dump(BASE_CONFIG))
        config["experiment"]["held_out_domains"].append("photo")
        with self.assertRaises(ConfigurationError):
            self._load(config)

    def test_rejects_non_positive_epochs(self):
        config = yaml.safe_load(yaml.safe_dump(BASE_CONFIG))
        config["training"]["epochs"] = 0
        with self.assertRaises(ConfigurationError):
            self._load(config)

    def test_rejects_boolean_batch_size(self):
        config = yaml.safe_load(yaml.safe_dump(BASE_CONFIG))
        config["training"]["batch_size"] = True
        with self.assertRaises(ConfigurationError):
            self._load(config)

    def test_rejects_invalid_learning_rate(self):
        config = yaml.safe_load(yaml.safe_dump(BASE_CONFIG))
        config["optimizer"]["learning_rate"] = float("nan")
        with self.assertRaises(ConfigurationError):
            self._load(config)

    def test_rejects_negative_weight_decay(self):
        config = yaml.safe_load(yaml.safe_dump(BASE_CONFIG))
        config["optimizer"]["weight_decay"] = -0.1
        with self.assertRaises(ConfigurationError):
            self._load(config)

    def test_rejects_persistent_workers_without_workers(self):
        config = yaml.safe_load(yaml.safe_dump(BASE_CONFIG))
        config["data"]["persistent_workers"] = True
        with self.assertRaises(ConfigurationError):
            self._load(config)

    def test_rejects_warn_only_without_determinism(self):
        config = yaml.safe_load(yaml.safe_dump(BASE_CONFIG))
        config["reproducibility"] = {"deterministic": False, "warn_only": True}
        with self.assertRaises(ConfigurationError):
            self._load(config)

    def test_rejects_missing_config_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ConfigurationError):
                load_vae_experiment_config(temporary, "missing.yaml")


if __name__ == "__main__":
    unittest.main()
