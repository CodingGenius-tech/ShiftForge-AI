"""Test-process bootstrap for deterministic CUDA/cuBLAS configuration.

unittest discovery imports this module first (its filename sorts first).
Set the cuBLAS workspace configuration before any test module can initialize
CUDA. Production entry points must still call configure_reproducibility()
before their own CUDA initialization.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


import unittest


class TestCUDAEnvironmentBootstrap(unittest.TestCase):
    def test_cublas_workspace_config_is_supported(self):
        self.assertIn(
            os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            {":4096:8", ":16:8"},
        )


if __name__ == "__main__":
    unittest.main()
