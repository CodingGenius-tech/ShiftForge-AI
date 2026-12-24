"""Infrastructure tests for post-training VAE evaluation helpers."""

import unittest

from src.generative.vae.evaluation import (
    VAEEvaluationError,
    _aggregate_metric_sums,
    _validate_run_id,
)


class TestVAEEvaluationHelpers(unittest.TestCase):
    def test_valid_run_id(self):
        self.assertEqual(_validate_run_id("20261219T220404_3fe430b8"),
                         "20261219T220404_3fe430b8")

    def test_rejects_empty_run_id(self):
        with self.assertRaises(VAEEvaluationError):
            _validate_run_id(" ")

    def test_rejects_path_traversal_run_id(self):
        for value in ("..", "../other", "folder\\run"):
            with self.subTest(value=value):
                with self.assertRaises(VAEEvaluationError):
                    _validate_run_id(value)

    def test_aggregates_sample_weighted_metric_sums(self):
        result = _aggregate_metric_sums({"mse": 10.0, "mae": 5.0}, 2)
        self.assertEqual(result, {"mse": 5.0, "mae": 2.5})

    def test_rejects_empty_aggregation(self):
        with self.assertRaises(VAEEvaluationError):
            _aggregate_metric_sums({"mse": 0.0}, 0)


if __name__ == "__main__":
    unittest.main()
