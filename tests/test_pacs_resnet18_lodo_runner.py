"""Infrastructure tests for the PACS ResNet-18 LODO runner.

These tests do not execute model computation and therefore do not imply that
CPU training/evaluation is supported.
"""
from __future__ import annotations

import unittest
from pathlib import Path

from src.experiments.pacs_resnet18_lodo import (
    PACSExperimentError,
    require_verified_protocol,
)
from src.utils.config import (
    ConfigurationError,
    _validate_compute_config,
    load_pacs_resnet18_experiment_config,
)


class TestPACSProtocolGate(unittest.TestCase):
    def test_unverified_protocol_blocks_training(self):
        with self.assertRaisesRegex(PACSExperimentError, "protocol_verified is false"):
            require_verified_protocol({"protocol_verified": False})

    def test_verified_protocol_requires_reference(self):
        with self.assertRaisesRegex(PACSExperimentError, "protocol_reference is required"):
            require_verified_protocol({"protocol_verified": True})

    def test_verified_protocol_with_reference_passes(self):
        require_verified_protocol({
            "protocol_verified": True,
            "protocol_reference": "Reviewed benchmark protocol reference",
        })


class TestGPUOnlyConfiguration(unittest.TestCase):
    @staticmethod
    def _compute_config(device_policy="cuda_required", cpu_fallback_allowed=False):
        return {
            "environment": {
                "operating_system": "Windows 11",
                "python": {"version": "3.11.9"},
                "deep_learning": {
                    "framework": "PyTorch",
                    "torch_version": "2.6.0+cu124",
                },
            },
            "hardware": {
                "system_ram_gb": 16,
                "gpu": {"name": "Test CUDA GPU", "vram_gb": 6},
            },
            "execution": {
                "device_policy": device_policy,
                "cpu_fallback_allowed": cpu_fallback_allowed,
            },
        }

    def test_cuda_only_policy_is_accepted(self):
        _validate_compute_config(self._compute_config())

    def test_prefer_cuda_policy_is_rejected(self):
        with self.assertRaisesRegex(ConfigurationError, "cuda_required"):
            _validate_compute_config(
                self._compute_config(device_policy="prefer_cuda_when_available")
            )

    def test_cpu_fallback_is_rejected(self):
        with self.assertRaisesRegex(ConfigurationError, "cpu_fallback_allowed"):
            _validate_compute_config(
                self._compute_config(cpu_fallback_allowed=True)
            )


class TestExperimentConfiguration(unittest.TestCase):
    def test_checked_in_experiment_config_is_loadable_and_protocol_is_verified(self):
        patch_root = Path(__file__).resolve().parents[1]
        config = load_pacs_resnet18_experiment_config(
            patch_root,
            patch_root / "configs" / "experiments" / "resnet18_pacs.yaml",
        )
        self.assertEqual(config["experiment"]["name"], "pacs-resnet18-lodo")
        self.assertTrue(config["evaluation"]["protocol_verified"])
        self.assertTrue(config["evaluation"]["protocol_reference"])
        self.assertEqual(
            config["evaluation"]["checkpoint_selection_metric"],
            "source_validation_loss",
        )
        self.assertTrue(config["evaluation"]["target_test_after_training_only"])


if __name__ == "__main__":
    unittest.main()


class TestPACSRunnerPilotAndPreflight(unittest.TestCase):
    def test_cuda_preflight_reports_device_memory(self):
        from unittest.mock import Mock, patch
        import torch
        from src.experiments.pacs_resnet18_lodo import _cuda_memory_preflight
        props = Mock(name="properties")
        props.name = "Mock CUDA GPU"
        with patch("src.experiments.pacs_resnet18_lodo.torch.cuda.mem_get_info", return_value=(3 * 1024**3, 6 * 1024**3)), \
            patch("src.experiments.pacs_resnet18_lodo.torch.cuda.get_device_properties", return_value=props):
            result = _cuda_memory_preflight(torch.device("cuda:0"))
        self.assertEqual(result["gpu_name"], "Mock CUDA GPU")
        self.assertEqual(result["free_vram_gb"], 3.0)

    def test_cuda_preflight_stops_below_threshold(self):
        from unittest.mock import Mock, patch
        import torch
        from src.experiments.pacs_resnet18_lodo import PACSExperimentError, _cuda_memory_preflight
        props = Mock()
        props.name = "Mock CUDA GPU"
        with patch("src.experiments.pacs_resnet18_lodo.torch.cuda.mem_get_info", return_value=(1024**3, 6 * 1024**3)), \
            patch("src.experiments.pacs_resnet18_lodo.torch.cuda.get_device_properties", return_value=props):
            with self.assertRaisesRegex(PACSExperimentError, "minimum required"):
                _cuda_memory_preflight(torch.device("cuda:0"))

    def test_cuda_preflight_rejects_cpu(self):
        import torch
        from src.experiments.pacs_resnet18_lodo import PACSExperimentError, _cuda_memory_preflight
        with self.assertRaisesRegex(PACSExperimentError, "requires CUDA"):
            _cuda_memory_preflight(torch.device("cpu"))
