
"""Tests for the ShiftForge convolutional VAE."""

import unittest

import torch

from src.generative.vae.model import ConvolutionalVAE, VAEError


class TestConvolutionalVAE(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "VAE model tests require CUDA. CPU fallback is prohibited."
            )

        cls.device = torch.device("cuda:0")

    def setUp(self):
        self.model = ConvolutionalVAE(
            input_channels=3,
            image_size=224,
            latent_dim=128,
        ).to(self.device)

    def test_forward_output_shapes(self):
        self.model.eval()
        images = torch.rand(2, 3, 224, 224, device=self.device)

        with torch.inference_mode():
            output = self.model(images)

        self.assertEqual(output["reconstruction"].shape, images.shape)
        self.assertEqual(output["mu"].shape, (2, 128))
        self.assertEqual(output["logvar"].shape, (2, 128))
        self.assertEqual(output["latent"].shape, (2, 128))

    def test_reconstruction_range(self):
        self.model.eval()
        images = torch.rand(2, 3, 224, 224, device=self.device)

        with torch.inference_mode():
            reconstruction = self.model(images)["reconstruction"]

        self.assertTrue(torch.isfinite(reconstruction).all().item())
        self.assertGreaterEqual(reconstruction.min().item(), 0.0)
        self.assertLessEqual(reconstruction.max().item(), 1.0)

    def test_reparameterization_shape(self):
        mu = torch.zeros(4, 128, device=self.device)
        logvar = torch.zeros(4, 128, device=self.device)

        latent = self.model.reparameterize(mu, logvar)

        self.assertEqual(latent.shape, mu.shape)
        self.assertTrue(torch.isfinite(latent).all().item())

    def test_reparameterization_allows_gradients(self):
        mu = torch.zeros(
            2, 128, device=self.device, requires_grad=True
        )
        logvar = torch.zeros(
            2, 128, device=self.device, requires_grad=True
        )

        latent = self.model.reparameterize(mu, logvar)
        latent.sum().backward()

        self.assertIsNotNone(mu.grad)
        self.assertIsNotNone(logvar.grad)

    def test_reparameterization_rejects_mismatched_shapes(self):
        mu = torch.zeros(2, 128, device=self.device)
        logvar = torch.zeros(2, 64, device=self.device)

        with self.assertRaises(VAEError):
            self.model.reparameterize(mu, logvar)

    def test_forward_rejects_wrong_image_shape(self):
        images = torch.rand(2, 3, 128, 128, device=self.device)

        with self.assertRaises(VAEError):
            self.model(images)

    def test_forward_rejects_values_outside_unit_range(self):
        images = torch.rand(2, 3, 224, 224, device=self.device)
        images[0, 0, 0, 0] = 1.5

        with self.assertRaises(VAEError):
            self.model(images)

    def test_forward_rejects_cpu_input(self):
        cpu_model = ConvolutionalVAE()

        images = torch.rand(1, 3, 224, 224)

        with self.assertRaises(RuntimeError):
            cpu_model(images)

    def test_sample_generates_cuda_images(self):
        self.model.train()

        with torch.inference_mode():
            samples = self.model.sample(2, device=self.device)

        self.assertEqual(samples.shape, (2, 3, 224, 224))
        self.assertTrue(samples.is_cuda)
        self.assertTrue(torch.isfinite(samples).all().item())
        self.assertGreaterEqual(samples.min().item(), 0.0)
        self.assertLessEqual(samples.max().item(), 1.0)

        self.assertTrue(self.model.training)

    def test_invalid_latent_dimension(self):
        with self.assertRaises(VAEError):
            ConvolutionalVAE(latent_dim=0)


if __name__ == "__main__":
    unittest.main()
