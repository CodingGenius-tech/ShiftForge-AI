import json
import tempfile
import unittest
from pathlib import Path

from src.utils.experiment import ExperimentError, ExperimentRun


class TestExperimentCrashRecovery(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = ExperimentRun.create(
            self.root, "crash-recovery", {"seed": 7}
        )

    def tearDown(self):
        self.temp.cleanup()

    def metadata(self):
        return json.loads((self.run.path / "run_metadata.json").read_text())

    def test_requires_explicit_process_stopped_confirmation(self):
        with self.assertRaisesRegex(ExperimentError, "confirm_process_stopped"):
            self.run.recover_after_crash(
                confirm_process_stopped=False,
                reason="Process was terminated.",
            )
        self.assertEqual(self.metadata()["status"], "running")

    def test_requires_non_empty_reason(self):
        with self.assertRaisesRegex(ExperimentError, "reason"):
            self.run.recover_after_crash(
                confirm_process_stopped=True,
                reason="   ",
            )
        self.assertEqual(self.metadata()["status"], "running")

    def test_recovers_running_run_as_interrupted(self):
        self.run.recover_after_crash(
            confirm_process_stopped=True,
            reason="Verified that the original Python process is no longer running.",
        )
        metadata = self.metadata()
        self.assertEqual(metadata["status"], "interrupted")
        self.assertEqual(
            metadata["recovery"]["method"],
            "explicit_operator_confirmation",
        )
        self.assertTrue(metadata["recovery"]["confirmed_process_stopped"])
        self.assertIn("original Python process", metadata["recovery"]["reason"])

    def test_rejects_recovery_of_completed_run(self):
        self.run.finalize("completed")
        with self.assertRaisesRegex(ExperimentError, "Only a run currently marked running"):
            self.run.recover_after_crash(
                confirm_process_stopped=True,
                reason="Verified process stopped.",
            )

    def test_recovered_run_can_use_existing_resume_flow(self):
        self.run.recover_after_crash(
            confirm_process_stopped=True,
            reason="Verified process stopped after an unexpected termination.",
        )
        resumed = ExperimentRun.resume(
            self.root, "crash-recovery", self.run.run_id,
            config={"seed": 7},
        )
        self.assertEqual(
            json.loads((resumed.path / "run_metadata.json").read_text())["status"],
            "running",
        )


if __name__ == "__main__":
    unittest.main()
