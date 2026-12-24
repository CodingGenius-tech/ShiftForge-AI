
"""Tests for the ShiftForge AI training controller."""
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.deep_learning.training.checkpoint import CheckpointManager
from src.deep_learning.training.controller import (
    TrainingController,
    TrainingControllerError,
)
from src.deep_learning.training.training_config import (
    TrainingConfig,
    build_optimizer,
)
from src.utils.experiment import ExperimentRun


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for controller model-compute tests")
class TestTrainingController(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.model = nn.Linear(4, 3)
        self.config = TrainingConfig(
            epochs=2,
            batch_size=4,
            learning_rate=0.01,
            momentum=0.9,
            weight_decay=0.0005,
            seed=42,
            num_workers=0,
        )
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.model = self.model.to(self.device)
        self.optimizer = build_optimizer(self.model, self.config)
        self.criterion = nn.CrossEntropyLoss().to(self.device)

        images = torch.randn(12, 4)
        labels = torch.randint(0, 3, (12,))
        dataset = TensorDataset(images, labels)

        self.train_loader = DataLoader(
            dataset, batch_size=4, shuffle=False
        )
        self.validation_loader = DataLoader(
            dataset, batch_size=4, shuffle=False
        )

        self.experiment = ExperimentRun.create(
            project_root=self.root,
            experiment_name="controller-tests",
            config={"epochs": self.config.epochs},
        )

        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=self.experiment.path / "checkpoints",
            best_metric="loss",
            mode="min",
        )

        self.controller = TrainingController(
            model=self.model,
            optimizer=self.optimizer,
            criterion=self.criterion,
            config=self.config,
            experiment=self.experiment,
            checkpoint_manager=self.checkpoint_manager,
            device=self.device,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_fit_completes_configured_epochs(self):
        result = self.controller.fit(
            self.train_loader,
            self.validation_loader,
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["epochs_completed"], 2)
        self.assertEqual(len(result["history"]), 2)
        self.assertIsNotNone(result["best_validation_loss"])

    def test_fit_creates_last_and_best_checkpoints(self):
        self.controller.fit(
            self.train_loader,
            self.validation_loader,
        )

        checkpoint_dir = self.experiment.path / "checkpoints"

        self.assertTrue((checkpoint_dir / "last.pt").is_file())
        self.assertTrue((checkpoint_dir / "best.pt").is_file())

    def test_fit_logs_epoch_metrics(self):
        self.controller.fit(
            self.train_loader,
            self.validation_loader,
        )

        metrics_path = self.experiment.path / "logs" / "metrics.jsonl"
        records = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
        ]

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["step"], 0)
        self.assertEqual(records[1]["step"], 1)

        logged_metrics = records[0]["metrics"]
        self.assertIn("train_loss", logged_metrics)
        self.assertIn("validation_loss", logged_metrics)
        self.assertIn("validation_accuracy", logged_metrics)

    def test_fit_finalizes_experiment(self):
        self.controller.fit(
            self.train_loader,
            self.validation_loader,
        )

        metadata_path = self.experiment.path / "run_metadata.json"
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["summary"]["epochs_completed"], 2)

    def test_empty_training_loader_is_rejected(self):
        empty_loader = DataLoader(
            TensorDataset(
                torch.empty(0, 4),
                torch.empty(0, dtype=torch.long),
            ),
            batch_size=4,
        )

        with self.assertRaises(TrainingControllerError):
            self.controller.fit(
                empty_loader,
                self.validation_loader,
            )

    def test_empty_validation_loader_is_rejected(self):
        empty_loader = DataLoader(
            TensorDataset(
                torch.empty(0, 4),
                torch.empty(0, dtype=torch.long),
            ),
            batch_size=4,
        )

        with self.assertRaises(TrainingControllerError):
            self.controller.fit(
                self.train_loader,
                empty_loader,
            )

    def test_rejects_non_loss_checkpoint_selection(self):
        invalid_manager = CheckpointManager(
            checkpoint_dir=self.experiment.path / "other_checkpoints",
            best_metric="accuracy",
            mode="max",
        )

        with self.assertRaises(TrainingControllerError):
            TrainingController(
                model=self.model,
                optimizer=self.optimizer,
                criterion=self.criterion,
                config=self.config,
                experiment=self.experiment,
                checkpoint_manager=invalid_manager,
                device=self.device,
            )

    def test_empty_loader_marks_experiment_failed(self):
        empty_loader = DataLoader(
            TensorDataset(
                torch.empty(0, 4),
                torch.empty(0, dtype=torch.long),
            ),
            batch_size=4,
        )

        with self.assertRaises(TrainingControllerError):
            self.controller.fit(empty_loader, self.validation_loader)

        metadata_path = self.experiment.path / "run_metadata.json"
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        self.assertEqual(metadata["status"], "failed")

    def test_parameterless_model_device_description(self):
        model = nn.Identity()
        self.assertEqual(
            TrainingController._resolve_device_description(
                self.controller
            ),
            str(self.device),
        )

    def test_device_description_for_parameterless_model(self):
        parameterless_model = nn.Identity()

        controller = TrainingController(
            model=parameterless_model,
            optimizer=self.optimizer,
            criterion=self.criterion,
            config=self.config,
            experiment=self.experiment,
            checkpoint_manager=self.checkpoint_manager,
            device=self.device,
        )

        self.assertEqual(
            controller._resolve_device_description(),
            str(self.device),
        )



if __name__ == "__main__":
    unittest.main()


class TestTrainingControllerRejectsCPU(unittest.TestCase):
    def test_cpu_device_is_rejected_at_construction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = nn.Linear(2, 2)
            config = TrainingConfig(epochs=1)
            optimizer = build_optimizer(model, config)
            run = ExperimentRun.create(root, "cpu-rejection", {})
            manager = CheckpointManager(run.path / "checkpoints")
            with self.assertRaisesRegex(TrainingControllerError, "CUDA-only"):
                TrainingController(
                    model=model,
                    optimizer=optimizer,
                    criterion=nn.CrossEntropyLoss(),
                    config=config,
                    experiment=run,
                    checkpoint_manager=manager,
                    device="cpu",
                )
