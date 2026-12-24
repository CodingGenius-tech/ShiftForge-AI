"""Unit tests for ShiftForge AI configuration loading and validation."""

from pathlib import Path
import tempfile
import unittest

import yaml

from src.utils.config import (
    ConfigurationError,
    load_project_configs,
    resolve_project_path,
)


PATHS_YAML = """\
project_root: "."
data:
  raw: "data/raw"
  metadata: "data/metadata"
experiments:
  root: "experiments"
"""

PACS_YAML = """\
dataset:
  id: "PACS"
  role: "primary_development_benchmark"
  root: "data/raw/PACS/pacs"
  image_root: "data/raw/PACS/pacs/images"
  official_split_directory: "data/raw/PACS/pacs/splits"
  domains: [art_painting, cartoon, photo, sketch]
  classes: [dog, elephant, giraffe, guitar, horse, house, person]
  image:
    expected_width: 227
    expected_height: 227
    channels: 3
    accepted_extensions: [.jpg, .jpeg, .png]
  metadata:
    dataset_manifest: "data/metadata/pacs_dataset_manifest.csv"
    split_manifest: "data/metadata/pacs_split_manifest.csv"
    dataset_summary: "data/metadata/pacs_dataset_summary.json"
    split_summary: "data/metadata/pacs_split_summary.json"
  split_policy:
    source: "official_split_files"
    validation_reference: "crossval"
    held_out_evaluation_reference: "test"
    preserve_official_split_files: true
"""


COMPUTE_YAML = """\
environment:
  operating_system: "Windows 11"
  python:
    version: "3.11.9"
  deep_learning:
    framework: "PyTorch"
    torch_version: "2.6.0+cu124"
hardware:
  system_ram_gb: 16
  gpu:
    name: "NVIDIA GeForce RTX 4050 Laptop GPU"
    vram_gb: 6
execution:
  device_policy: "cuda_required"
  cpu_fallback_allowed: false
"""



class TestConfigLoader(unittest.TestCase):
    def _make_project(self, root: Path) -> None:
        (root / "configs" / "dataset").mkdir(parents=True)
        (root / "configs" / "compute").mkdir(parents=True)
        (root / "configs" / "paths.yaml").write_text(PATHS_YAML, encoding="utf-8")
        (root / "configs" / "dataset" / "pacs.yaml").write_text(PACS_YAML, encoding="utf-8")
        (root / "configs" / "compute" / "local_gpu.yaml").write_text(COMPUTE_YAML, encoding="utf-8")

        for relative in (
            "data/raw/PACS/pacs/images",
            "data/raw/PACS/pacs/splits",
            "data/metadata",
        ):
            (root / relative).mkdir(parents=True, exist_ok=True)

        for relative in (
            "data/metadata/pacs_dataset_manifest.csv",
            "data/metadata/pacs_split_manifest.csv",
            "data/metadata/pacs_dataset_summary.json",
            "data/metadata/pacs_split_summary.json",
        ):
            (root / relative).write_text("placeholder\n", encoding="utf-8")

    def test_loads_valid_project_configs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._make_project(root)
            config = load_project_configs(root)
            self.assertEqual(config["pacs"]["dataset"]["id"], "PACS")
            self.assertEqual(len(config["pacs"]["dataset"]["domains"]), 4)
            self.assertEqual(len(config["pacs"]["dataset"]["classes"]), 7)

    def test_can_load_without_dataset_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "dataset").mkdir(parents=True)
            (root / "configs" / "compute").mkdir(parents=True)
            (root / "configs" / "paths.yaml").write_text(PATHS_YAML, encoding="utf-8")
            (root / "configs" / "dataset" / "pacs.yaml").write_text(PACS_YAML, encoding="utf-8")
            (root / "configs" / "compute" / "local_gpu.yaml").write_text(COMPUTE_YAML, encoding="utf-8")
            config = load_project_configs(root, require_dataset_files=False)
            self.assertEqual(config["pacs"]["dataset"]["id"], "PACS")

    def test_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ConfigurationError):
                resolve_project_path(root, "../outside")

    def test_rejects_absolute_configured_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ConfigurationError):
                resolve_project_path(temporary, str(Path(temporary).resolve()))

    def test_rejects_missing_pacs_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._make_project(root)
            (root / "data/metadata/pacs_split_manifest.csv").unlink()
            with self.assertRaises(ConfigurationError):
                load_project_configs(root)

    def test_rejects_invalid_pacs_domain_list(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._make_project(root)
            pacs_path = root / "configs/dataset/pacs.yaml"
            config = yaml.safe_load(pacs_path.read_text(encoding="utf-8"))
            config["dataset"]["domains"].remove("sketch")
            pacs_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                load_project_configs(root)


if __name__ == "__main__":
    unittest.main()
