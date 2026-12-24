"""Unit tests for ShiftForge AI reproducibility utilities."""

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.utils.reproducibility import (
    ReproducibilityError,
    capture_reproducibility_metadata,
    configure_reproducibility,
    write_reproducibility_manifest,
)


class TestReproducibility(unittest.TestCase):
    def test_same_seed_repeats_python_numpy_and_torch_sequences(self):
        configure_reproducibility(1234)
        first = (random.random(), float(np.random.rand()), torch.rand(1).item())

        configure_reproducibility(1234)
        second = (random.random(), float(np.random.rand()), torch.rand(1).item())

        self.assertEqual(first, second)

    def test_different_seed_changes_random_sequence(self):
        configure_reproducibility(10)
        first = (random.random(), float(np.random.rand()), torch.rand(1).item())

        configure_reproducibility(11)
        second = (random.random(), float(np.random.rand()), torch.rand(1).item())

        self.assertNotEqual(first, second)

    def test_deterministic_mode_is_opt_in(self):
        result = configure_reproducibility(42, deterministic=False)
        self.assertFalse(result["deterministic"])
        self.assertFalse(torch.are_deterministic_algorithms_enabled())

    def test_deterministic_mode_can_be_enabled(self):
        result = configure_reproducibility(42, deterministic=True, warn_only=True)
        self.assertTrue(result["deterministic"])
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
        # Restore default non-deterministic setting for the test process.
        configure_reproducibility(42, deterministic=False)

    def test_rejects_invalid_seed(self):
        for seed in (-1, 1.5, True, "7"):
            with self.subTest(seed=seed):
                with self.assertRaises(ReproducibilityError):
                    configure_reproducibility(seed)

    def test_metadata_contains_research_context_and_config_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metadata = capture_reproducibility_metadata(
                seed=7,
                project_root=root,
                config={"seed": 7, "model": {"name": "resnet18"}},
                experiment_context={
                    "benchmark": "PACS",
                    "split_policy": "leave_one_domain_out",
                },
                deterministic=False,
            )

            self.assertEqual(metadata["randomness"]["seed"], 7)
            self.assertEqual(metadata["software"]["pytorch"], torch.__version__)
            self.assertEqual(
                metadata["experiment_context"]["benchmark"], "PACS"
            )
            self.assertEqual(len(metadata["configuration"]["sha256"]), 64)

    def test_writes_valid_json_manifest_inside_project(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = {"seed": 3, "nested": {"path": Path("data/raw")}}
            output = write_reproducibility_manifest(
                manifest,
                project_root=root,
                output_path="experiments/run_001/reproducibility.json",
            )

            self.assertTrue(output.is_file())
            loaded = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(loaded["seed"], 3)
            self.assertEqual(loaded["nested"]["path"], "data/raw")

    def test_rejects_manifest_path_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ReproducibilityError):
                write_reproducibility_manifest(
                    {"seed": 1},
                    project_root=temporary,
                    output_path="../outside.json",
                )

    def test_rejects_absolute_manifest_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            absolute = str(Path(temporary) / "manifest.json")
            with self.assertRaises(ReproducibilityError):
                write_reproducibility_manifest(
                    {"seed": 1},
                    project_root=temporary,
                    output_path=absolute,
                )

    def test_rejects_non_json_extension(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ReproducibilityError):
                write_reproducibility_manifest(
                    {"seed": 1},
                    project_root=temporary,
                    output_path="manifest.yaml",
                )


if __name__ == "__main__":
    unittest.main()
