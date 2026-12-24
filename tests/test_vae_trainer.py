
import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.generative.vae.loss import VAELoss
from src.generative.vae.model import ConvolutionalVAE
from src.generative.vae.trainer import (
    VAETrainerError,
    _build_epoch_metrics,
    _unpack_vae_batch,
    train_vae_one_epoch,
    validate_vae,
)


class TestVAETrainerHelpers(unittest.TestCase):

    def test_unpack_batch_extracts_images(self):
        images = torch.rand(2, 3, 32, 32)
        labels = torch.tensor([0, 1])

        result = _unpack_vae_batch((images, labels))

        self.assertIs(result, images)

    def test_unpack_batch_accepts_additional_metadata(self):
        images = torch.rand(2, 3, 32, 32)
        labels = torch.tensor([0, 1])
        metadata = [{"domain": "photo"}, {"domain": "sketch"}]

        result = _unpack_vae_batch((images, labels, metadata))

        self.assertIs(result, images)

    def test_unpack_batch_rejects_invalid_structure(self):
        with self.assertRaises(ValueError):
            _unpack_vae_batch(torch.rand(2, 3, 32, 32))

    def test_unpack_batch_rejects_non_tensor_images(self):
        with self.assertRaises(TypeError):
            _unpack_vae_batch(("not a tensor", torch.tensor([0])))

    def test_unpack_batch_rejects_wrong_dimensions(self):
        with self.assertRaises(ValueError):
            _unpack_vae_batch(
                (torch.rand(3, 32, 32), torch.tensor([0]))
            )

    def test_unpack_batch_rejects_empty_batch(self):
        with self.assertRaises(ValueError):
            _unpack_vae_batch(
                (torch.empty(0, 3, 32, 32), torch.empty(0, dtype=torch.long))
            )

    def test_unpack_batch_rejects_non_finite_images(self):
        images = torch.rand(2, 3, 32, 32)
        images[0, 0, 0, 0] = float("nan")

        with self.assertRaises(FloatingPointError):
            _unpack_vae_batch((images, torch.tensor([0, 1])))

    def test_unpack_batch_rejects_values_outside_range(self):
        images = torch.rand(2, 3, 32, 32)
        images[0, 0, 0, 0] = 1.5

        with self.assertRaises(ValueError):
            _unpack_vae_batch((images, torch.tensor([0, 1])))

    def test_epoch_metrics_are_sample_weighted(self):
        metrics = _build_epoch_metrics(
            {
                "total_loss": 40.0,
                "reconstruction_loss": 32.0,
                "kl_loss": 8.0,
            },
            samples=4,
            batches=2,
        )

        self.assertEqual(metrics["total_loss"], 10.0)
        self.assertEqual(metrics["reconstruction_loss"], 8.0)
        self.assertEqual(metrics["kl_loss"], 2.0)
        self.assertEqual(metrics["samples"], 4)
        self.assertEqual(metrics["batches"], 2)

    def test_epoch_metrics_reject_empty_data(self):
        with self.assertRaises(ValueError):
            _build_epoch_metrics(
                {
                    "total_loss": 0.0,
                    "reconstruction_loss": 0.0,
                    "kl_loss": 0.0,
                },
                samples=0,
                batches=0,
            )


    def test_epoch_metrics_reject_non_finite_accumulated_values(self):
        for metric_name in ("total_loss", "reconstruction_loss", "kl_loss"):
            totals = {
                "total_loss": 4.0,
                "reconstruction_loss": 3.0,
                "kl_loss": 1.0,
            }
            totals[metric_name] = float("nan")
            with self.subTest(metric=metric_name):
                with self.assertRaises(FloatingPointError):
                    _build_epoch_metrics(totals, samples=2, batches=1)

    def test_epoch_metrics_reject_missing_component(self):
        with self.assertRaises(ValueError):
            _build_epoch_metrics(
                {"total_loss": 4.0, "reconstruction_loss": 3.0},
                samples=2,
                batches=1,
            )


class _DeterministicValidationVAE(nn.Module):
    """Small deterministic VAE-shaped module for aggregation tests."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, images):
        mu = torch.zeros(
            images.shape[0], 2, device=images.device, dtype=images.dtype
        )
        logvar = torch.zeros_like(mu)
        return {
            "reconstruction": images * self.scale,
            "mu": mu,
            "logvar": logvar,
            "latent": mu,
        }


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required.")
class TestVAETrainerCUDA(unittest.TestCase):

    def setUp(self):
        self.device = torch.device("cuda")
        self.model = ConvolutionalVAE(
            input_channels=3,
            image_size=32,
            latent_dim=8,
        )
        self.criterion = VAELoss(beta=1.0)

        images = torch.rand(4, 3, 32, 32)
        labels = torch.tensor([0, 1, 2, 3])

        self.loader = DataLoader(
            TensorDataset(images, labels),
            batch_size=2,
            shuffle=False,
        )

    def test_training_epoch_completes_on_cuda(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=1e-4,
        )

        metrics = train_vae_one_epoch(
            self.model,
            self.loader,
            self.criterion,
            optimizer,
            device=self.device,
        )

        self.assertEqual(metrics["samples"], 4)
        self.assertEqual(metrics["batches"], 2)

        for key in (
            "total_loss",
            "reconstruction_loss",
            "kl_loss",
        ):
            self.assertTrue(torch.isfinite(torch.tensor(metrics[key])))
            self.assertGreaterEqual(metrics[key], 0.0)

    def test_training_epoch_updates_model_parameters(self):
        before = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=1e-4,
        )

        train_vae_one_epoch(
            self.model,
            self.loader,
            self.criterion,
            optimizer,
            device=self.device,
        )

        changed = any(
            not torch.equal(old, new.detach().cpu())
            for old, new in zip(before, self.model.parameters())
        )

        self.assertTrue(changed)


    def test_validation_does_not_update_model_state(self):
        self.model.to(self.device)

        before = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
        }

        validate_vae(
            self.model,
            self.loader,
            self.criterion,
            device=self.device,
        )

        after = self.model.state_dict()

        self.assertEqual(set(before), set(after))

        for name in before:
            self.assertTrue(
                torch.equal(before[name], after[name]),
                msg=f"Model state changed during validation: {name}",
            )

    def test_validation_restores_training_mode(self):
        self.model.train()

        validate_vae(
            self.model,
            self.loader,
            self.criterion,
            device=self.device,
        )

        self.assertTrue(self.model.training)

    def test_validation_preserves_evaluation_mode(self):
        self.model.eval()

        validate_vae(
            self.model,
            self.loader,
            self.criterion,
            device=self.device,
        )

        self.assertFalse(self.model.training)

    def test_validation_returns_expected_metrics(self):
        metrics = validate_vae(
            self.model,
            self.loader,
            self.criterion,
            device=self.device,
        )

        self.assertEqual(metrics["samples"], 4)
        self.assertEqual(metrics["batches"], 2)
        self.assertGreaterEqual(metrics["total_loss"], 0.0)


    def test_validation_aggregates_unequal_batch_sizes_by_sample(self):
        images = torch.linspace(
            0.05, 0.95, steps=5 * 3 * 8 * 8
        ).reshape(5, 3, 8, 8)
        labels = torch.zeros(5, dtype=torch.long)
        loader = DataLoader(
            TensorDataset(images, labels), batch_size=3, shuffle=False
        )
        model = _DeterministicValidationVAE().to(self.device)
        criterion = VAELoss(beta=1.0)

        metrics = validate_vae(model, loader, criterion, device=self.device)

        cuda_images = images.to(self.device)
        per_sample = (
            (cuda_images * 0.5 - cuda_images).pow(2)
            .flatten(start_dim=1)
            .sum(dim=1)
        )
        expected = per_sample.mean().item()

        self.assertEqual(metrics["samples"], 5)
        self.assertEqual(metrics["batches"], 2)
        self.assertAlmostEqual(
            metrics["reconstruction_loss"], expected, places=5
        )
        self.assertAlmostEqual(metrics["kl_loss"], 0.0, places=7)
        self.assertAlmostEqual(metrics["total_loss"], expected, places=5)

    def test_validation_rejects_empty_loader(self):
        empty_loader = DataLoader(
            TensorDataset(
                torch.empty(0, 3, 32, 32),
                torch.empty(0, dtype=torch.long),
            ),
            batch_size=2,
            shuffle=False,
        )
        with self.assertRaises(ValueError):
            validate_vae(
                self.model, empty_loader, self.criterion, device=self.device
            )

    def test_training_rejects_invalid_gradient_clip_value(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=1e-4,
        )

        with self.assertRaises(ValueError):
            train_vae_one_epoch(
                self.model,
                self.loader,
                self.criterion,
                optimizer,
                device=self.device,
                gradient_clip_norm=0.0,
            )

    def test_training_rejects_cpu_device_request(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=1e-4,
        )

        with self.assertRaises(RuntimeError):
            train_vae_one_epoch(
                self.model,
                self.loader,
                self.criterion,
                optimizer,
                device="cpu",
            )


if __name__ == "__main__":
    unittest.main()
