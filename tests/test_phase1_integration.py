"""End-to-end integration test for the Phase 1 infrastructure foundation."""

from __future__ import annotations

import json
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.utils.config import load_project_configs
from src.utils.experiment import ExperimentRun
from src.utils.reproducibility import (
    capture_reproducibility_metadata,
    configure_reproducibility,
    write_reproducibility_manifest,
)


class TestPhase1InfrastructureIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.project_root = Path(self.temp.name) / "isolated_project"
        self.project_root.mkdir()

        source_root = Path(__file__).resolve().parents[1]
        source_configs = source_root / "configs"
        if not source_configs.is_dir():
            self.fail(f"Project configs directory not found: {source_configs}")

        # Copy the real project configuration set into an isolated temporary
        # project. No experiment artifacts are written into the working repo.
        shutil.copytree(source_configs, self.project_root / "configs")

    def tearDown(self):
        self.temp.cleanup()

    def test_configuration_reproducibility_and_experiment_lifecycle(self):
        # Preserve process-global random/determinism state so this integration
        # test does not leak settings into other tests.
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        deterministic_enabled = torch.are_deterministic_algorithms_enabled()
        deterministic_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        cudnn_deterministic = torch.backends.cudnn.deterministic
        cudnn_benchmark = torch.backends.cudnn.benchmark
        old_hash_seed = os.environ.get("PYTHONHASHSEED")
        old_cublas_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

        try:
            # 1. Load the actual project YAML configuration files.
            configs = load_project_configs(
                self.project_root,
                require_dataset_files=False,
            )
            self.assertEqual(configs["pacs"]["dataset"]["id"], "PACS")
            self.assertEqual(
                set(configs["pacs"]["dataset"]["domains"]),
                {"art_painting", "cartoon", "photo", "sketch"},
            )
            self.assertTrue(configs["resolved_paths"])
            self.assertEqual(
                configs["pacs_paths"]["image_root"].resolve(),
                (self.project_root / "data/raw/PACS/pacs/images").resolve(),
            )

            # 2. Apply seed configuration and capture reproducibility metadata.
            seed_record = configure_reproducibility(seed=2026, deterministic=False)
            self.assertEqual(seed_record["seed"], 2026)
            self.assertFalse(seed_record["deterministic"])

            config_snapshot = {
                "pacs": configs["pacs"]["dataset"],
                "compute": configs["compute"],
                "seed": 2026,
            }
            reproducibility = capture_reproducibility_metadata(
                seed=2026,
                project_root=self.project_root,
                config=config_snapshot,
                experiment_context={
                    "phase": "phase_1_infrastructure_integration",
                    "benchmark": "PACS",
                },
                deterministic=False,
            )
            self.assertEqual(reproducibility["randomness"]["seed"], 2026)
            self.assertIsNotNone(reproducibility["configuration"]["sha256"])

            # 3. Create an isolated run using the same configuration and
            # reproducibility records.
            run = ExperimentRun.create(
                self.project_root,
                experiment_name="phase-1-integration",
                config=config_snapshot,
                reproducibility_manifest=reproducibility,
                run_name="infrastructure-smoke-test",
            )
            self.assertTrue(run.path.is_relative_to(self.project_root.resolve()))
            self.assertTrue((run.path / "config_snapshot.json").is_file())
            self.assertTrue((run.path / "reproducibility_snapshot.json").is_file())

            # 4. Write the standalone reproducibility manifest inside this run.
            manifest_path = write_reproducibility_manifest(
                reproducibility,
                project_root=self.project_root,
                output_path=run.relative_path + "/artifacts/reproducibility_manifest.json",
            )
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(manifest_path.is_relative_to(run.path))

            # 5. Exercise structured metrics and event logging.
            run.log_metrics(
                {"smoke_test_metric": 1.0, "configuration_loaded": 1.0},
                step=0,
            )
            run.log_event(
                "integration_checkpoint",
                {"configuration": "loaded", "reproducibility": "captured"},
            )

            metric_records = [
                json.loads(line)
                for line in (run.path / "logs/metrics.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            event_records = [
                json.loads(line)
                for line in (run.path / "logs/events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(metric_records[-1]["metrics"]["smoke_test_metric"], 1.0)
            self.assertTrue(any(item["event"] == "integration_checkpoint" for item in event_records))

            # 6. Finalize and verify lifecycle metadata.
            run.finalize(
                "completed",
                {"integration_test": "passed"},
            )
            final_metadata = json.loads(
                (run.path / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(final_metadata["status"], "completed")
            self.assertEqual(final_metadata["summary"]["integration_test"], "passed")

            # 7. Confirm all generated outputs stayed within the temporary root.
            for path in run.path.rglob("*"):
                self.assertTrue(path.resolve().is_relative_to(self.project_root.resolve()))

        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
            torch.use_deterministic_algorithms(
                deterministic_enabled,
                warn_only=deterministic_warn_only,
            )
            torch.backends.cudnn.deterministic = cudnn_deterministic
            torch.backends.cudnn.benchmark = cudnn_benchmark

            if old_hash_seed is None:
                os.environ.pop("PYTHONHASHSEED", None)
            else:
                os.environ["PYTHONHASHSEED"] = old_hash_seed
            if old_cublas_config is None:
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            else:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = old_cublas_config


if __name__ == "__main__":
    unittest.main()
