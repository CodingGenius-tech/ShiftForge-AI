
"""Integration tests for the synthetic training pipeline."""

import json
import tempfile
import unittest

import torch
from pathlib import Path

from scripts.validate_training_pipeline import run_synthetic_training


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for integration model-compute tests")
class TestTrainingPipelineIntegration(unittest.TestCase):

    def test_end_to_end_synthetic_training_pipeline(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)

            result = run_synthetic_training(
                project_root,
                epochs=2,
                seed=42,
            )

            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["epochs_completed"], 2)
            self.assertEqual(len(result["history"]), 2)

            self.assertTrue(result["synthetic_data_only"])
            self.assertFalse(result["target_test_used"])

            run_path = project_root / result["run_path"]

            self.assertTrue(
                (run_path / "checkpoints" / "last.pt").is_file()
            )
            self.assertTrue(
                (run_path / "checkpoints" / "best.pt").is_file()
            )

            self.assertTrue(
                (run_path / "logs" / "metrics.jsonl").is_file()
            )
            self.assertTrue(
                (run_path / "logs" / "events.jsonl").is_file()
            )
            self.assertTrue(
                (run_path / "reproducibility_snapshot.json").is_file()
            )

            metadata = json.loads(
                (run_path / "run_metadata.json").read_text(
                    encoding="utf-8"
                )
            )

            self.assertEqual(metadata["status"], "completed")
            self.assertEqual(result["metric_records"], 2)


if __name__ == "__main__":
    unittest.main()
