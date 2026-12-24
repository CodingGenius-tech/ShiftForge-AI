import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from src.deep_learning.training.checkpoint import CheckpointManager, CheckpointError


class TestCheckpointResumeState(unittest.TestCase):
    def test_round_trip_scheduler_history_and_loader_generator(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = nn.Linear(2, 2)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
            generator = torch.Generator().manual_seed(8)
            manager = CheckpointManager(Path(tmp))
            path = manager.save_last(
                model, optimizer, 0, {"loss": 1.0},
                scheduler=scheduler, history=[{"epoch": 0, "loss": 1.0}],
                dataloader_generator=generator,
            )
            expected_gen = generator.get_state().clone()
            restored_model = nn.Linear(2, 2)
            restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.5)
            restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, step_size=1)
            restored_generator = torch.Generator()
            result = manager.load(
                path, restored_model, restored_optimizer,
                scheduler=restored_scheduler, dataloader_generator=restored_generator,
            )
            self.assertEqual(result["format_version"], 2)
            self.assertEqual(result["history"], [{"epoch": 0, "loss": 1.0}])
            self.assertTrue(torch.equal(expected_gen, restored_generator.get_state()))

    def test_resume_requires_rng_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = nn.Linear(2, 2)
            manager = CheckpointManager(Path(tmp))
            path = manager.save_last(model, None, 0, {"loss": 1.0}, capture_rng=False)
            with self.assertRaises(CheckpointError):
                manager.load(path, nn.Linear(2, 2), restore_rng=True)


if __name__ == "__main__":
    unittest.main()
