import json
import os
import tempfile
import unittest
from pathlib import Path

from src.utils.experiment import ExperimentError, ExperimentRun


class TestExperimentRun(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def create_run(self):
        return ExperimentRun.create(
            self.root,
            "PACS Baseline",
            {"seed": 42, "data_root": Path("data/raw/PACS")},
            reproducibility_manifest={"seed": 42, "deterministic": False},
        )

    def test_creates_project_local_run_structure_and_snapshots(self):
        run = self.create_run()
        # Compare canonical, case-normalized paths for Windows compatibility.
        project_root = os.path.normcase(os.path.realpath(self.root))
        run_path = os.path.normcase(os.path.realpath(run.path))
        self.assertEqual(os.path.commonpath([project_root, run_path]), project_root)
        for folder in ("logs", "checkpoints", "artifacts", "evaluation"):
            self.assertTrue((run.path / folder).is_dir())
        config = json.loads((run.path / "config_snapshot.json").read_text())
        self.assertEqual(config["data_root"], "data/raw/PACS")
        self.assertTrue((run.path / "reproducibility_snapshot.json").is_file())
        metadata = json.loads((run.path / "run_metadata.json").read_text())
        self.assertEqual(metadata["status"], "running")
        self.assertEqual(metadata["experiment_name"], "pacs-baseline")

    def test_run_ids_are_unique(self):
        first = self.create_run()
        second = self.create_run()
        self.assertNotEqual(first.run_id, second.run_id)

    def test_logs_metrics_as_jsonl(self):
        run = self.create_run()
        run.log_metrics({"loss": 0.42, "accuracy": 0.81}, step=3)
        lines = (run.path / "logs" / "metrics.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record["step"], 3)
        self.assertEqual(record["metrics"]["loss"], 0.42)

    def test_rejects_invalid_metric_values_and_steps(self):
        run = self.create_run()
        with self.assertRaises(ExperimentError):
            run.log_metrics({"loss": float("nan")})
        with self.assertRaises(ExperimentError):
            run.log_metrics({"loss": True})
        with self.assertRaises(ExperimentError):
            run.log_metrics({"loss": 0.5}, step=-1)

    def test_logs_structured_events(self):
        run = self.create_run()
        run.log_event("validation_started", {"domain": "sketch"})
        records = (run.path / "logs" / "events.jsonl").read_text().splitlines()
        record = json.loads(records[-1])
        self.assertEqual(record["event"], "validation_started")
        self.assertEqual(record["details"]["domain"], "sketch")

    def test_finalize_updates_status_and_blocks_further_writes(self):
        run = self.create_run()
        run.finalize("completed", {"best_accuracy": 0.83})
        metadata = json.loads((run.path / "run_metadata.json").read_text())
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["summary"]["best_accuracy"], 0.83)
        with self.assertRaises(ExperimentError):
            run.log_metrics({"loss": 0.1})
        with self.assertRaises(ExperimentError):
            run.finalize()

    def test_rejects_invalid_experiment_name_and_config(self):
        with self.assertRaises(ExperimentError):
            ExperimentRun.create(self.root, "../outside", {})
        with self.assertRaises(ExperimentError):
            ExperimentRun.create(self.root, "valid", ["not", "a", "mapping"])

    def test_rejects_non_json_metadata_values(self):
        with self.assertRaises(ExperimentError):
            ExperimentRun.create(self.root, "valid", {"bad": object()})

    def test_rejects_nonexistent_project_root(self):
        with self.assertRaises(ExperimentError):
            ExperimentRun.create(self.root / "missing", "valid", {})


if __name__ == "__main__":
    unittest.main()
