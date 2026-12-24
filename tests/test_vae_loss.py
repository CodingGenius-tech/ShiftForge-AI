
"""Tests for the ShiftForge VAE loss function."""

import unittest

import torch

from src.generative.vae.loss import VAELoss, VAELossError


class TestVAELoss(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "VAE loss tests require CUDA. CPU fallback is prohibited."
            )

        cls.device = torch.device("cuda:0")

    def setUp(self):
        self.batch_size = 2
        self.latent_dim = 4

        self.target = torch.zeros(
            self.batch_size, 3, 8, 8,
            device=self.device,
        )

        self.reconstruction = torch.ones_like(self.target)

        self.mu = torch.zeros(
            self.batch_size, self.latent_dim,
            device=self.device,
        )

        self.logvar = torch.zeros_like(self.mu)

    def test_reconstruction_loss(self):
        criterion = VAELoss(beta=1.0)

        result = criterion(
            self.reconstruction,
            self.target,
            self.mu,
            self.logvar,
        )

        expected = torch.tensor(
            3 * 8 * 8,
            dtype=torch.float32,
            device=self.device,
        )

        self.assertTrue(
            torch.allclose(result["reconstruction_loss"], expected)
        )

    def test_kl_loss_for_standard_normal(self):
        criterion = VAELoss(beta=1.0)

        result = criterion(
            self.reconstruction,
            self.target,
            self.mu,
            self.logvar,
        )

        self.assertTrue(
            torch.allclose(
                result["kl_loss"],
                torch.tensor(0.0, device=self.device),
            )
        )

    def test_total_loss_with_beta(self):
        beta = 2.0
        criterion = VAELoss(beta=beta)

        self.mu.fill_(1.0)

        result = criterion(
            self.reconstruction,
            self.target,
            self.mu,
            self.logvar,
        )

        expected_reconstruction = 3 * 8 * 8
        expected_kl = 0.5 * self.latent_dim

        expected_total = (
            expected_reconstruction + beta * expected_kl
        )

        self.assertAlmostEqual(
            result["total_loss"].item(),
            expected_total,
            places=4,
        )

    def test_loss_returns_all_components(self):
        criterion = VAELoss()

        result = criterion(
            self.reconstruction,
            self.target,
            self.mu,
            self.logvar,
        )

        self.assertEqual(
            set(result.keys()),
            {"total_loss", "reconstruction_loss", "kl_loss"},
        )

    def test_gradients_propagate(self):
        criterion = VAELoss()

        reconstruction = self.reconstruction.clone().requires_grad_(True)
        mu = self.mu.clone().requires_grad_(True)
        logvar = self.logvar.clone().requires_grad_(True)

        result = criterion(
            reconstruction,
            self.target,
            mu,
            logvar,
        )

        result["total_loss"].backward()

        self.assertIsNotNone(reconstruction.grad)
        self.assertIsNotNone(mu.grad)
        self.assertIsNotNone(logvar.grad)

    def test_rejects_mismatched_image_shapes(self):
        criterion = VAELoss()

        wrong_target = torch.zeros(
            2, 3, 16, 16,
            device=self.device,
        )

        with self.assertRaises(VAELossError):
            criterion(
                self.reconstruction,
                wrong_target,
                self.mu,
                self.logvar,
            )

    def test_rejects_cpu_tensors(self):
        criterion = VAELoss()

        with self.assertRaises(VAELossError):
            criterion(
                self.reconstruction.cpu(),
                self.target.cpu(),
                self.mu.cpu(),
                self.logvar.cpu(),
            )

    def test_rejects_negative_beta(self):
        with self.assertRaises(VAELossError):
            VAELoss(beta=-1.0)

    def test_rejects_non_finite_beta(self):
        with self.assertRaises(VAELossError):
            VAELoss(beta=float("inf"))

    def test_rejects_non_finite_inputs(self):
        criterion = VAELoss()

        invalid_mu = self.mu.clone()
        invalid_mu[0, 0] = float("nan")

        with self.assertRaises(VAELossError):
            criterion(
                self.reconstruction,
                self.target,
                invalid_mu,
                self.logvar,
            )


if __name__ == "__main__":
    unittest.main()
