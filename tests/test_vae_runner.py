"""Tests for initialization-only VAE experiment runner."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.generative.vae.runner import (
    VAERunnerError,
    initialize_vae_experiment,
)


class TestInitializeVAEExperiment(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.root.mkdir(exist_ok=True)

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("src.generative.vae.runner.VAECheckpointController")
    @patch("src.generative.vae.runner.build_vae_lodo_dataloaders")
    @patch("src.generative.vae.runner.build_vae_optimizer")
    @patch("src.generative.vae.runner.build_vae_components")
    @patch("src.generative.vae.runner.run_vae_gpu_preflight")
    @patch("src.generative.vae.runner.ExperimentRun")
    @patch("src.generative.vae.runner.capture_reproducibility_metadata")
    @patch("src.generative.vae.runner.configure_reproducibility")
    @patch("src.generative.vae.runner.load_vae_config")
    @patch("src.generative.vae.runner.load_project_configs")
    @patch("src.generative.vae.runner.load_vae_experiment_config")
    def test_initializes_components_without_training(
        self,
        load_experiment,
        load_project,
        load_model_config,
        configure_repro,
        capture_metadata,
        experiment_run,
        preflight,
        build_components,
        build_optimizer,
        build_loaders,
        checkpoint_controller,
    ):
        experiment = {
            "experiment": {
                "name": "vae-pacs-lodo",
                "held_out_domains": [
                    "art_painting", "cartoon", "photo", "sketch"
                ],
            },
            "training": {
                "epochs": 50, "batch_size": 4, "seed": 42,
                "gradient_clip_norm": None,
            },
            "optimizer": {
                "name": "adam", "learning_rate": 1e-4, "weight_decay": 0.0
            },
            "data": {
                "num_workers": 0, "pin_memory": True,
                "persistent_workers": False, "prefetch_factor": 2,
            },
            "reproducibility": {"deterministic": True, "warn_only": False},
        }
        model_config = {
            "model": {"image_size": 224, "input_channels": 3}
        }
        project_config = {
            "pacs": {"dataset": {
                "domains": ["art_painting", "cartoon", "photo", "sketch"],
                "classes": ["dog", "elephant", "giraffe", "guitar",
                            "horse", "house", "person"],
            }},
            "pacs_paths": {
                "root": self.root / "data",
                "image_root": self.root / "data" / "images",
                "official_split_directory": self.root / "data" / "splits",
            },
        }
        fake_run = MagicMock()
        fake_run.run_id = "run-test"
        fake_run.path = self.root / "outputs" / "run-test"
        fake_run.relative_path = "outputs/experiments/vae-pacs-lodo/run-test"
        fake_model, fake_criterion, fake_optimizer = object(), object(), object()
        fake_loaders = {
            "train": MagicMock(dataset=MagicMock(__len__=lambda self: 8), __len__=lambda self: 2),
            "validation": MagicMock(dataset=MagicMock(__len__=lambda self: 4), __len__=lambda self: 1),
        }

        load_experiment.return_value = experiment
        load_project.return_value = project_config
        load_model_config.return_value = model_config
        capture_metadata.return_value = {"manifest": True}
        experiment_run.create.return_value = fake_run
        preflight.return_value = {
            "status": "completed",
            "largest_passed_batch_size": 4,
            "training_performed": False,
        }
        build_components.return_value = (fake_model, fake_criterion)
        build_optimizer.return_value = fake_optimizer
        build_loaders.return_value = fake_loaders
        checkpoint_controller.return_value = object()

        result = initialize_vae_experiment(self.root)

        self.assertEqual(result["report"]["status"], "initialized")
        self.assertFalse(result["report"]["training_performed"])
        self.assertFalse(result["report"]["target_test_accessed"])
        self.assertFalse(result["report"]["checkpoint_saved"])
        self.assertEqual(len(result["dataloaders"]), 4)
        self.assertEqual(build_loaders.call_count, 4)
        fake_run.finalize.assert_not_called()

    @patch("src.generative.vae.runner.load_vae_experiment_config")
    def test_rejects_missing_project_root(self, load_experiment):
        with self.assertRaises(VAERunnerError):
            initialize_vae_experiment(self.root / "missing")
        load_experiment.assert_not_called()

    @patch("src.generative.vae.runner.VAECheckpointController")
    @patch("src.generative.vae.runner.build_vae_lodo_dataloaders")
    @patch("src.generative.vae.runner.build_vae_optimizer")
    @patch("src.generative.vae.runner.build_vae_components")
    @patch("src.generative.vae.runner.run_vae_gpu_preflight")
    @patch("src.generative.vae.runner.ExperimentRun")
    @patch("src.generative.vae.runner.capture_reproducibility_metadata")
    @patch("src.generative.vae.runner.configure_reproducibility")
    @patch("src.generative.vae.runner.load_vae_config")
    @patch("src.generative.vae.runner.load_project_configs")
    @patch("src.generative.vae.runner.load_vae_experiment_config")
    def test_preflight_failure_finalizes_run_as_failed(
        self,
        load_experiment, load_project, load_model_config,
        configure_repro, capture_metadata, experiment_run,
        preflight, build_components, build_optimizer, build_loaders,
        checkpoint_controller,
    ):
        experiment = {
            "experiment": {"name": "vae-pacs-lodo", "held_out_domains": []},
            "training": {"seed": 42},
            "optimizer": {
                "name": "adam",
                "learning_rate": 1e-4,
                "weight_decay": 0.0,
            },
            "data": {
                "num_workers": 0,
                "pin_memory": True,
                "persistent_workers": False,
                "prefetch_factor": 2,
            },
            "reproducibility": {"deterministic": True, "warn_only": False},
        }
        load_experiment.return_value = experiment
        load_project.return_value = {}
        load_model_config.return_value = {}
        capture_metadata.return_value = {}
        fake_run = MagicMock()
        fake_run.run_id = "run-test"
        experiment_run.create.return_value = fake_run
        preflight.return_value = {
            "status": "stopped_on_oom",
            "largest_passed_batch_size": None,
        }

        with self.assertRaises(VAERunnerError):
            initialize_vae_experiment(self.root)

        fake_run.finalize.assert_called_once()
        self.assertEqual(fake_run.finalize.call_args.kwargs["status"], "failed")
        build_components.assert_not_called()
        build_loaders.assert_not_called()


if __name__ == "__main__":
    unittest.main()
