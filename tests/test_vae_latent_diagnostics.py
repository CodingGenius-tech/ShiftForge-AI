import unittest

import torch

from src.generative.vae.latent_diagnostics import (
    VAELatentDiagnosticsError,
    _accumulate_batch,
    _finalize_latent_sums,
    _validate_latent_batch,
)


class TestVAELatentDiagnosticHelpers(unittest.TestCase):
    def test_rejects_mismatched_latent_shapes(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required by the project policy.")
        mu = torch.zeros(2, 3, device="cuda")
        logvar = torch.zeros(2, 4, device="cuda")
        with self.assertRaises(VAELatentDiagnosticsError):
            _validate_latent_batch(mu, logvar)

    def test_rejects_non_finite_latent_values(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required by the project policy.")
        mu = torch.tensor([[0.0, float("nan")]], device="cuda")
        logvar = torch.zeros_like(mu)
        with self.assertRaises(VAELatentDiagnosticsError):
            _validate_latent_batch(mu, logvar)

    def test_accumulates_latent_sufficient_statistics(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required by the project policy.")
        mu = torch.tensor([[0.0, 1.0], [2.0, 3.0]], device="cuda")
        logvar = torch.zeros_like(mu)
        stats = {
            "count": 0,
            "sum_mu": torch.zeros(2, dtype=torch.float64, device="cuda"),
            "sum_mu_squared": torch.zeros(2, dtype=torch.float64, device="cuda"),
            "sum_posterior_variance": torch.zeros(2, dtype=torch.float64, device="cuda"),
            "sum_logvar": torch.zeros(2, dtype=torch.float64, device="cuda"),
            "sum_kl": torch.zeros(2, dtype=torch.float64, device="cuda"),
        }
        _accumulate_batch(stats, mu, logvar)
        self.assertEqual(stats["count"], 2)
        self.assertTrue(torch.allclose(stats["sum_mu"].cpu(), torch.tensor([2., 4.], dtype=torch.float64)))

    def test_finalizes_active_units_and_aggregated_moments(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required by the project policy.")
        mu = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], device="cuda")
        logvar = torch.zeros_like(mu)
        stats = {
            "count": 0,
            "sum_mu": torch.zeros(2, dtype=torch.float64, device="cuda"),
            "sum_mu_squared": torch.zeros(2, dtype=torch.float64, device="cuda"),
            "sum_posterior_variance": torch.zeros(2, dtype=torch.float64, device="cuda"),
            "sum_logvar": torch.zeros(2, dtype=torch.float64, device="cuda"),
            "sum_kl": torch.zeros(2, dtype=torch.float64, device="cuda"),
        }
        _accumulate_batch(stats, mu, logvar)
        result = _finalize_latent_sums(
            count=stats["count"],
            sum_mu=stats["sum_mu"],
            sum_mu_squared=stats["sum_mu_squared"],
            sum_posterior_variance=stats["sum_posterior_variance"],
            sum_logvar=stats["sum_logvar"],
            sum_kl=stats["sum_kl"],
        )
        self.assertEqual(result["active_unit_count"], 1)
        self.assertEqual(result["latent_dim"], 2)
        self.assertEqual(len(result["mean_kl_per_dimension"]), 2)
        self.assertGreater(result["moment_matched_aggregated_posterior_kl_total"], 0.0)

    def test_rejects_empty_aggregation(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        values = torch.zeros(2, dtype=torch.float64, device=device)
        with self.assertRaises(VAELatentDiagnosticsError):
            _finalize_latent_sums(
                count=0,
                sum_mu=values,
                sum_mu_squared=values,
                sum_posterior_variance=values,
                sum_logvar=values,
                sum_kl=values,
            )

    def test_rejects_negative_active_unit_threshold(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        values = torch.zeros(2, dtype=torch.float64, device=device)
        with self.assertRaises(VAELatentDiagnosticsError):
            _finalize_latent_sums(
                count=1,
                sum_mu=values,
                sum_mu_squared=values,
                sum_posterior_variance=values,
                sum_logvar=values,
                sum_kl=values,
                active_unit_variance_threshold=-1.0,
            )


if __name__ == "__main__":
    unittest.main()
