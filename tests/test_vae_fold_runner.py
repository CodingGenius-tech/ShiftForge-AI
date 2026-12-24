"""Unit tests for independent PACS VAE LODO fold orchestration."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.generative.vae.fold_runner import (
    VAEFoldRunnerError,
    run_vae_lodo_folds,
)


DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]


def _loader():
    images = torch.rand(4, 3, 8, 8)
    labels = torch.zeros(4, dtype=torch.long)
    return DataLoader(
        TensorDataset(images, labels),
        batch_size=2,
        generator=torch.Generator().manual_seed(123),
    )


class TestVAEFoldRunnerValidation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = MagicMock()
        self.run.path = self.root
        self.initialization = {
            "run": self.run,
            "report": {
                "status": "initialized",
                "target_test_accessed": False,
                "training_performed": False,
                "gpu_preflight": {
                    "status": "completed",
                    "cpu_fallback_used": False,
                },
            },
            "dataloaders": {
                domain: {"train": _loader(), "validation": _loader()}
                for domain in DOMAINS
            },
            "model_config": {"model": {"name": "fake"}},
            "experiment_config": {
                "experiment": {"held_out_domains": list(DOMAINS)},
                "training": {
                    "epochs": 2,
                    "seed": 42,
                    "gradient_clip_norm": None,
                },
                "optimizer": {"name": "adam", "learning_rate": 1e-4, "weight_decay": 0.0},
                "reproducibility": {"deterministic": True, "warn_only": False},
            },
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_rejects_target_test_loader(self):
        self.initialization["dataloaders"]["photo"]["test"] = _loader()
        with self.assertRaisesRegex(VAEFoldRunnerError, "exactly train and validation"):
            run_vae_lodo_folds(self.initialization)

    def test_rejects_missing_fold(self):
        del self.initialization["dataloaders"]["photo"]
        with self.assertRaisesRegex(VAEFoldRunnerError, "do not match"):
            run_vae_lodo_folds(self.initialization)

    def test_rejects_uninitialized_run(self):
        self.initialization["report"]["status"] = "failed"
        with self.assertRaises(VAEFoldRunnerError):
            run_vae_lodo_folds(self.initialization)

    def test_rejects_more_than_configured_epochs(self):
        with self.assertRaisesRegex(VAEFoldRunnerError, "cannot exceed"):
            run_vae_lodo_folds(self.initialization, max_epochs=3)


class TestVAEFoldRunnerIsolation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = MagicMock()
        self.run.path = self.root
        self.initialization = {
            "run": self.run,
            "report": {
                "status": "initialized",
                "target_test_accessed": False,
                "training_performed": False,
                "gpu_preflight": {
                    "status": "completed",
                    "cpu_fallback_used": False,
                },
            },
            "dataloaders": {
                domain: {"train": _loader(), "validation": _loader()}
                for domain in DOMAINS
            },
            "model_config": {"model": {"name": "fake"}},
            "experiment_config": {
                "experiment": {"held_out_domains": list(DOMAINS)},
                "training": {
                    "epochs": 2,
                    "seed": 42,
                    "gradient_clip_norm": None,
                },
                "optimizer": {"name": "adam", "learning_rate": 1e-4, "weight_decay": 0.0},
                "reproducibility": {"deterministic": True, "warn_only": False},
            },
        }

    def tearDown(self):
        self.temp.cleanup()

    @patch("src.generative.vae.fold_runner.validate_vae")
    @patch("src.generative.vae.fold_runner.train_vae_one_epoch")
    @patch("src.generative.vae.fold_runner.VAECheckpointController")
    @patch("src.generative.vae.fold_runner.build_vae_optimizer")
    @patch("src.generative.vae.fold_runner.build_vae_components")
    @patch("src.generative.vae.fold_runner.configure_reproducibility")
    def test_creates_fresh_model_optimizer_and_checkpoint_controller_per_fold(
        self, configure, build_components, build_optimizer, controller_cls,
        train_epoch, validate,
    ):
        models = [object() for _ in DOMAINS]
        criteria = [object() for _ in DOMAINS]
        optimizers = [object() for _ in DOMAINS]
        build_components.side_effect = list(zip(models, criteria))
        build_optimizer.side_effect = optimizers

        controllers = []
        for domain in DOMAINS:
            controller = MagicMock()
            controller.checkpoint_dir = self.root / domain / "checkpoints"
            controller.checkpoint_dir.mkdir(parents=True)
            controller.resume.side_effect = FileNotFoundError()
            controller.save_epoch.return_value = {
                "best_checkpoint": None,
                "last_checkpoint": None,
            }
            controllers.append(controller)
        controller_cls.side_effect = controllers

        metrics = {
            "total_loss": 10.0,
            "reconstruction_loss": 9.0,
            "kl_loss": 1.0,
            "samples": 4,
            "batches": 2,
        }
        train_epoch.return_value = metrics
        validate.return_value = metrics

        result = run_vae_lodo_folds(self.initialization, max_epochs=1, resume=False)

        self.assertEqual(result["status"], "partial")
        self.assertEqual(build_components.call_count, 4)
        self.assertEqual(build_optimizer.call_count, 4)
        self.assertEqual(controller_cls.call_count, 4)
        self.assertEqual(train_epoch.call_count, 4)
        self.assertEqual(validate.call_count, 4)

        seen_models = [call.args[0] for call in train_epoch.call_args_list]
        self.assertEqual(len({id(model) for model in seen_models}), 4)
        seen_optimizers = [call.args[3] for call in train_epoch.call_args_list]
        self.assertEqual(len({id(optimizer) for optimizer in seen_optimizers}), 4)

        checkpoint_paths = [call.args[0] for call in controller_cls.call_args_list]
        self.assertEqual(len({str(path) for path in checkpoint_paths}), 4)
        self.assertFalse(result["training_performed"] is False)
        self.assertTrue(all(not fold["target_test_accessed"] for fold in result["folds"].values()))
        self.run.finalize.assert_called_once()
        self.assertEqual(self.run.finalize.call_args.kwargs["status"], "interrupted")

    @patch("src.generative.vae.fold_runner.validate_vae")
    @patch("src.generative.vae.fold_runner.train_vae_one_epoch")
    @patch("src.generative.vae.fold_runner.VAECheckpointController")
    @patch("src.generative.vae.fold_runner.build_vae_optimizer")
    @patch("src.generative.vae.fold_runner.build_vae_components")
    @patch("src.generative.vae.fold_runner.configure_reproducibility")
    def test_resume_restores_each_fold_from_its_own_checkpoint(
        self, configure, build_components, build_optimizer, controller_cls,
        train_epoch, validate,
    ):
        build_components.side_effect = [(object(), object()) for _ in DOMAINS]
        build_optimizer.side_effect = [object() for _ in DOMAINS]
        controllers = []
        for domain in DOMAINS:
            controller = MagicMock()
            controller.checkpoint_dir = self.root / domain / "checkpoints"
            controller.checkpoint_dir.mkdir(parents=True)
            (controller.checkpoint_dir / "last.pt").touch()
            controller.resume.return_value = {
                "start_epoch": 2,
                "history": [{"epoch": 1}],
            }
            controller.save_epoch.return_value = {}
            controllers.append(controller)
        controller_cls.side_effect = controllers
        metrics = {
            "total_loss": 10.0,
            "reconstruction_loss": 9.0,
            "kl_loss": 1.0,
            "samples": 4,
            "batches": 2,
        }
        train_epoch.return_value = metrics
        validate.return_value = metrics

        result = run_vae_lodo_folds(self.initialization, max_epochs=2, resume=True)

        self.assertEqual(result["status"], "completed")
        for controller in controllers:
            controller.resume.assert_called_once()
            self.assertEqual(controller.resume.call_args.kwargs["train_dataloader"],
                             self.initialization["dataloaders"][
                                 next(d for d, c in zip(DOMAINS, controllers) if c is controller)
                             ]["train"])
        self.assertEqual(train_epoch.call_count, 4)
        self.assertTrue(all(item["resumed"] for item in result["folds"].values()))
        self.run.finalize.assert_called_once()
        self.assertEqual(self.run.finalize.call_args.kwargs["status"], "completed")

    def test_resume_advances_by_per_invocation_epoch_cap(self):
        from unittest.mock import patch

        metrics = {
            "total_loss": 10.0,
            "reconstruction_loss": 9.0,
            "kl_loss": 1.0,
            "samples": 4,
            "batches": 2,
        }
        self.initialization["experiment_config"]["training"]["epochs"] = 3

        with patch("src.generative.vae.fold_runner.configure_reproducibility"), \
             patch("src.generative.vae.fold_runner.build_vae_components") as build_components, \
             patch("src.generative.vae.fold_runner.build_vae_optimizer") as build_optimizer, \
             patch("src.generative.vae.fold_runner.VAECheckpointController") as controller_cls, \
             patch("src.generative.vae.fold_runner.train_vae_one_epoch", return_value=metrics) as train_epoch, \
             patch("src.generative.vae.fold_runner.validate_vae", return_value=metrics):
            build_components.side_effect = [(object(), object()) for _ in DOMAINS]
            build_optimizer.side_effect = [object() for _ in DOMAINS]
            controllers = []
            for domain in DOMAINS:
                checkpoint_dir = self.root / domain / "checkpoints"
                checkpoint_dir.mkdir(parents=True)
                (checkpoint_dir / "last.pt").touch()
                controller = MagicMock()
                controller.checkpoint_dir = checkpoint_dir
                controller.resume.return_value = {
                    "start_epoch": 2,
                    "history": [{"epoch": 1}],
                }
                controllers.append(controller)
            controller_cls.side_effect = controllers

            result = run_vae_lodo_folds(
                self.initialization, max_epochs=1, resume=True
            )

        self.assertEqual(train_epoch.call_count, 4)
        self.assertEqual(result["status"], "partial")
        for fold in result["folds"].values():
            self.assertEqual(fold["start_epoch"], 2)
            self.assertEqual(fold["completed_epoch"], 2)
            self.assertEqual(fold["status"], "partial")
        self.run.finalize.assert_called_once()
        self.assertEqual(self.run.finalize.call_args.kwargs["status"], "interrupted")


if __name__ == "__main__":
    unittest.main()
