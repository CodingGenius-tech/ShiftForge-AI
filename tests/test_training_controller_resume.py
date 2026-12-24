import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.deep_learning.training.checkpoint import CheckpointManager
from src.deep_learning.training.controller import TrainingController
from src.deep_learning.training.training_config import TrainingConfig, build_optimizer
from src.utils.experiment import ExperimentRun


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for controller resume tests")
class TestTrainingControllerResume(unittest.TestCase):
    def test_resumes_at_next_epoch_and_preserves_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = TrainingConfig(
                epochs=2, batch_size=2, learning_rate=0.01,
                momentum=0.9, weight_decay=0.0005, seed=17, num_workers=0,
            )
            dataset = TensorDataset(torch.ones(4, 2), torch.zeros(4, dtype=torch.long))
            train_loader = DataLoader(
                dataset, batch_size=2, shuffle=True,
                generator=torch.Generator().manual_seed(17),
            )
            validation_loader = DataLoader(dataset, batch_size=2, shuffle=False)

            run = ExperimentRun.create(root, "resume-test", {"epochs": 2})
            device = torch.device("cuda", torch.cuda.current_device())
            model = nn.Linear(2, 2).to(device)
            optimizer = build_optimizer(model, config)
            manager = CheckpointManager(run.path / "checkpoints")
            prior_history = [{
                "epoch": 0, "train_loss": 1.0, "train_accuracy": 0.5,
                "train_samples": 4, "validation_loss": 0.9,
                "validation_accuracy": 0.5, "validation_samples": 4,
                "best_checkpoint_updated": 1,
            }]
            metrics = {
                "loss": 0.9, "accuracy": 0.5,
                "train_loss": 1.0, "train_accuracy": 0.5,
                "validation_loss": 0.9, "validation_accuracy": 0.5,
            }
            manager.save_last(
                model, optimizer, 0, metrics,
                history=prior_history, dataloader_generator=train_loader.generator,
            )
            manager.save_best(
                model, optimizer, 0, metrics,
                history=prior_history, dataloader_generator=train_loader.generator,
            )
            run.finalize("interrupted", {"epochs_completed": 1})

            resumed_run = ExperimentRun.resume(
                root, "resume-test", run.run_id, config={"epochs": 2}
            )
            resumed_model = nn.Linear(2, 2).to(device)
            resumed_optimizer = build_optimizer(resumed_model, config)
            resumed_manager = CheckpointManager(resumed_run.path / "checkpoints")
            controller = TrainingController(
                model=resumed_model, optimizer=resumed_optimizer,
                criterion=nn.CrossEntropyLoss(), config=config,
                experiment=resumed_run, checkpoint_manager=resumed_manager,
                device=device,
            )

            with patch(
                "src.deep_learning.training.controller.train_one_epoch",
                return_value={"loss": 0.7, "accuracy": 0.75, "samples": 4},
            ) as train_mock, patch(
                "src.deep_learning.training.controller.evaluate",
                return_value={"loss": 0.8, "accuracy": 0.75, "samples": 4},
            ):
                result = controller.fit(
                    train_loader, validation_loader,
                    resume_from=str(resumed_run.path / "checkpoints" / "last.pt"),
                )

            self.assertEqual(train_mock.call_count, 1)
            self.assertEqual(result["epochs_completed"], 2)
            self.assertEqual([row["epoch"] for row in result["history"]], [0, 1])
            self.assertEqual(result["history"][0]["train_loss"], 1.0)
            self.assertEqual(result["history"][1]["train_loss"], 0.7)


if __name__ == "__main__":
    unittest.main()
