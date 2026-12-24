"""Tests for early cuBLAS deterministic configuration.

These tests replace the module-level torch dependency with a small fake object.
They do not patch PyTorch's internal module attributes or initialize CUDA.
"""

import os
import types
import unittest
from unittest import mock

import src.utils.reproducibility as reproducibility


class TestCUBLASWorkspaceConfiguration(unittest.TestCase):

    def setUp(self):
        self.original = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)

    def tearDown(self):
        if self.original is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = self.original

    def make_fake_torch(self, *, cuda_initialized=False, manual_seed=None):
        fake_cudnn = types.SimpleNamespace(
            deterministic=False,
            benchmark=False,
        )
        fake_cuda = types.SimpleNamespace(
            is_initialized=lambda: cuda_initialized,
            is_available=lambda: False,
            manual_seed_all=mock.Mock(),
        )
        return types.SimpleNamespace(
            cuda=fake_cuda,
            manual_seed=manual_seed or mock.Mock(),
            use_deterministic_algorithms=mock.Mock(),
            backends=types.SimpleNamespace(cudnn=fake_cudnn),
        )

    def test_default_is_set_before_torch_manual_seed(self):
        def assert_env_before_seed(seed):
            self.assertEqual(
                os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                ":4096:8",
            )

        fake_torch = self.make_fake_torch(
            manual_seed=mock.Mock(side_effect=assert_env_before_seed),
        )

        with mock.patch.object(reproducibility, "torch", fake_torch):
            result = reproducibility.configure_reproducibility(
                7,
                deterministic=True,
            )

        self.assertEqual(
            result["cublas_workspace_config"],
            ":4096:8",
        )
        fake_torch.manual_seed.assert_called_once_with(7)
        fake_torch.use_deterministic_algorithms.assert_called_once_with(
            True,
            warn_only=False,
        )
        self.assertTrue(fake_torch.backends.cudnn.deterministic)
        self.assertFalse(fake_torch.backends.cudnn.benchmark)

    def test_existing_supported_configuration_is_preserved(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        fake_torch = self.make_fake_torch()

        with mock.patch.object(reproducibility, "torch", fake_torch):
            result = reproducibility.configure_reproducibility(
                7,
                deterministic=True,
            )

        self.assertEqual(
            result["cublas_workspace_config"],
            ":16:8",
        )
        fake_torch.manual_seed.assert_called_once_with(7)

    def test_invalid_configuration_is_rejected(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = "invalid"

        with self.assertRaisesRegex(
            reproducibility.ReproducibilityError,
            "must be",
        ):
            reproducibility.configure_reproducibility(
                7,
                deterministic=True,
            )

    def test_late_deterministic_setup_is_rejected(self):
        fake_torch = self.make_fake_torch(cuda_initialized=True)

        with mock.patch.object(reproducibility, "torch", fake_torch):
            with self.assertRaisesRegex(
                reproducibility.ReproducibilityError,
                "after CUDA initialization",
            ):
                reproducibility.configure_reproducibility(
                    7,
                    deterministic=True,
                )

        fake_torch.manual_seed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
