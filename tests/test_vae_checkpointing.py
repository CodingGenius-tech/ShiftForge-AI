
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from src.utils.reproducibility import configure_reproducibility
import tempfile
import unittest
from pathlib import Path
import math

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.generative.vae.checkpointing import (
    VAECheckpointController,
    VAECheckpointError,
)
from src.generative.vae.loss import VAELoss
from src.generative.vae.model import ConvolutionalVAE
from src.generative.vae.trainer import (
    train_vae_one_epoch,
    validate_vae,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required.")
class TestVAECheckpointing(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.checkpoint_dir = Path(self.temp.name) / "checkpoints"

        self.device = torch.device("cuda")

        self.model = ConvolutionalVAE(
            input_channels=3,
            image_size=32,
            latent_dim=8,
        ).to(self.device)

        self.criterion = VAELoss(beta=1.0).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=1e-4,
        )

        images = torch.rand(4, 3, 32, 32)
        labels = torch.tensor([0, 1, 2, 3])

        self.generator = torch.Generator().manual_seed(123)

        self.loader = DataLoader(
            TensorDataset(images, labels),
            batch_size=2,
            shuffle=True,
            generator=self.generator,
        )

        self.controller = VAECheckpointController(
            self.checkpoint_dir
        )

    def tearDown(self):
        self.temp.cleanup()

    def _run_one_epoch(self):
        train_metrics = train_vae_one_epoch(
            self.model,
            self.loader,
            self.criterion,
            self.optimizer,
            device=self.device,
        )

        validation_metrics = validate_vae(
            self.model,
            self.loader,
            self.criterion,
            device=self.device,
        )

        return train_metrics, validation_metrics

    def _save_epoch(self, epoch, history):
        train_metrics, validation_metrics = self._run_one_epoch()

        result = self.controller.save_epoch(
            model=self.model,
            optimizer=self.optimizer,
            epoch=epoch,
            train_metrics=train_metrics,
            validation_metrics=validation_metrics,
            history=history,
            train_dataloader=self.loader,
        )

        return result, train_metrics, validation_metrics

    def test_save_creates_last_and_best_checkpoints(self):
        result, _, _ = self._save_epoch(1, [])

        self.assertTrue(
            (self.checkpoint_dir / "last.pt").is_file()
        )
        self.assertTrue(
            (self.checkpoint_dir / "best.pt").is_file()
        )
        self.assertIsNotNone(result["best_checkpoint"])
        self.assertIsNotNone(result["last_checkpoint"])

    def test_checkpoint_contains_epoch_and_metrics(self):
        self._save_epoch(1, [])

        payload = torch.load(
            self.checkpoint_dir / "last.pt",
            map_location="cpu",
            weights_only=True,
        )

        self.assertEqual(payload["epoch"], 1)
        self.assertIn("validation_total_loss", payload["metrics"])
        self.assertIn("train_total_loss", payload["metrics"])

    def test_checkpoint_contains_history(self):
        self._save_epoch(1, [])

        payload = torch.load(
            self.checkpoint_dir / "last.pt",
            map_location="cpu",
            weights_only=True,
        )

        self.assertEqual(len(payload["history"]), 1)
        self.assertEqual(payload["history"][0]["epoch"], 1)

    def test_checkpoint_contains_rng_and_loader_state(self):
        self._save_epoch(1, [])

        payload = torch.load(
            self.checkpoint_dir / "last.pt",
            map_location="cpu",
            weights_only=True,
        )

        self.assertIsNotNone(payload["rng_state"])
        self.assertIsNotNone(
            payload["dataloader_generator_state"]
        )

    def test_resume_restores_next_epoch_and_history(self):
        self._save_epoch(1, [])

        new_model = ConvolutionalVAE(
            input_channels=3,
            image_size=32,
            latent_dim=8,
        ).to(self.device)

        new_optimizer = torch.optim.AdamW(
            new_model.parameters(),
            lr=1e-4,
        )

        new_generator = torch.Generator().manual_seed(999)

        new_loader = DataLoader(
            self.loader.dataset,
            batch_size=2,
            shuffle=True,
            generator=new_generator,
        )

        new_controller = VAECheckpointController(
            self.checkpoint_dir
        )

        state = new_controller.resume(
            model=new_model,
            optimizer=new_optimizer,
            train_dataloader=new_loader,
        )

        self.assertEqual(state["completed_epoch"], 1)
        self.assertEqual(state["start_epoch"], 2)
        self.assertEqual(len(state["history"]), 1)
        self.assertTrue(state["exact_rng_restored"])
        self.assertTrue(state["dataloader_state_restored"])

    def test_resume_restores_optimizer_state(self):
        self._save_epoch(1, [])

        new_model = ConvolutionalVAE(
            input_channels=3,
            image_size=32,
            latent_dim=8,
        ).to(self.device)

        new_optimizer = torch.optim.AdamW(
            new_model.parameters(),
            lr=1e-4,
        )

        new_loader = DataLoader(
            self.loader.dataset,
            batch_size=2,
            shuffle=True,
            generator=torch.Generator().manual_seed(999),
        )

        new_controller = VAECheckpointController(
            self.checkpoint_dir
        )

        new_controller.resume(
            model=new_model,
            optimizer=new_optimizer,
            train_dataloader=new_loader,
        )

        self.assertTrue(new_optimizer.state)

    def test_best_checkpoint_is_not_replaced_by_worse_validation(self):
        result, train_metrics, validation_metrics = self._save_epoch(
            1, []
        )

        best_payload_before = torch.load(
            self.checkpoint_dir / "best.pt",
            map_location="cpu",
            weights_only=True,
        )

        worse_validation = dict(validation_metrics)
        worse_validation["total_loss"] += 1000.0

        second_result = self.controller.save_epoch(
            model=self.model,
            optimizer=self.optimizer,
            epoch=2,
            train_metrics=train_metrics,
            validation_metrics=worse_validation,
            history=[
                {
                    "epoch": 1,
                    "train_total_loss": train_metrics["total_loss"],
                    "train_reconstruction_loss": train_metrics[
                        "reconstruction_loss"
                    ],
                    "train_kl_loss": train_metrics["kl_loss"],
                    "validation_total_loss": validation_metrics[
                        "total_loss"
                    ],
                    "validation_reconstruction_loss": validation_metrics[
                        "reconstruction_loss"
                    ],
                    "validation_kl_loss": validation_metrics["kl_loss"],
                    "train_samples": train_metrics["samples"],
                    "validation_samples": validation_metrics["samples"],
                    "train_batches": train_metrics["batches"],
                    "validation_batches": validation_metrics["batches"],
                }
            ],
            train_dataloader=self.loader,
        )

        best_payload_after = torch.load(
            self.checkpoint_dir / "best.pt",
            map_location="cpu",
            weights_only=True,
        )

        self.assertIsNone(second_result["best_checkpoint"])
        self.assertEqual(
            best_payload_before["epoch"],
            best_payload_after["epoch"],
        )
        self.assertEqual(
            second_result["last_checkpoint"],
            self.checkpoint_dir / "last.pt",
        )

    def test_missing_checkpoint_is_rejected(self):
        new_controller = VAECheckpointController(
            self.checkpoint_dir
        )

        with self.assertRaises(FileNotFoundError):
            new_controller.resume(
                model=self.model,
                optimizer=self.optimizer,
                train_dataloader=self.loader,
            )

    def test_invalid_epoch_is_rejected(self):
        train_metrics, validation_metrics = self._run_one_epoch()

        with self.assertRaises(VAECheckpointError):
            self.controller.save_epoch(
                model=self.model,
                optimizer=self.optimizer,
                epoch=0,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                history=[],
                train_dataloader=self.loader,
            )

    def test_non_finite_metrics_are_rejected(self):
        train_metrics, validation_metrics = self._run_one_epoch()
        invalid_validation = dict(validation_metrics)
        invalid_validation["total_loss"] = float("nan")

        with self.assertRaises(VAECheckpointError):
            self.controller.save_epoch(
                model=self.model,
                optimizer=self.optimizer,
                epoch=1,
                train_metrics=train_metrics,
                validation_metrics=invalid_validation,
                history=[],
                train_dataloader=self.loader,
            )

    def test_history_must_be_contiguous(self):
        train_metrics, validation_metrics = self._run_one_epoch()

        with self.assertRaises(VAECheckpointError):
            self.controller.save_epoch(
                model=self.model,
                optimizer=self.optimizer,
                epoch=2,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                history=[],
                train_dataloader=self.loader,
            )

    def test_interrupted_resume_matches_uninterrupted_training(self):
        seed = 2026

        # Control cuDNN algorithm selection during this comparison. Restore
        # the process-wide flags afterward so other tests are unaffected.
        previous_cudnn_deterministic = torch.backends.cudnn.deterministic
        previous_cudnn_benchmark = torch.backends.cudnn.benchmark
        previous_deterministic_algorithms = (
            torch.are_deterministic_algorithms_enabled()
        )

        try:
            self._assert_interrupted_resume_equivalence(seed)
        finally:
            torch.use_deterministic_algorithms(
                previous_deterministic_algorithms
            )
            torch.backends.cudnn.deterministic = previous_cudnn_deterministic
            torch.backends.cudnn.benchmark = previous_cudnn_benchmark

    def _assert_interrupted_resume_equivalence(self, seed):
        # Experiment A: uninterrupted execution.
        configure_reproducibility(seed, deterministic=True)

        model_a = ConvolutionalVAE(
            input_channels=3,
            image_size=32,
            latent_dim=8,
        ).to(self.device)

        optimizer_a = torch.optim.AdamW(
            model_a.parameters(),
            lr=1e-4,
        )

        generator_a = torch.Generator().manual_seed(seed + 1)

        loader_a = DataLoader(
            self.loader.dataset,
            batch_size=2,
            shuffle=True,
            generator=generator_a,
            num_workers=0,
        )

        controller_a = VAECheckpointController(
            self.checkpoint_dir
        )

        train_1 = train_vae_one_epoch(
            model_a, loader_a, self.criterion,
            optimizer_a, device=self.device,
        )
        val_1 = validate_vae(
            model_a, loader_a, self.criterion,
            device=self.device,
        )

        controller_a.save_epoch(
            model=model_a,
            optimizer=optimizer_a,
            epoch=1,
            train_metrics=train_1,
            validation_metrics=val_1,
            history=[],
            train_dataloader=loader_a,
        )

        train_2_a = train_vae_one_epoch(
            model_a, loader_a, self.criterion,
            optimizer_a, device=self.device,
        )
        val_2_a = validate_vae(
            model_a, loader_a, self.criterion,
            device=self.device,
        )

        expected_parameters = {
            key: value.detach().cpu().clone()
            for key, value in model_a.state_dict().items()
        }

        # Experiment B: reconstruct, then restore epoch 1.
        configure_reproducibility(seed, deterministic=True)

        model_b = ConvolutionalVAE(
            input_channels=3,
            image_size=32,
            latent_dim=8,
        ).to(self.device)

        optimizer_b = torch.optim.AdamW(
            model_b.parameters(),
            lr=1e-4,
        )

        generator_b = torch.Generator().manual_seed(seed + 1)

        loader_b = DataLoader(
            self.loader.dataset,
            batch_size=2,
            shuffle=True,
            generator=generator_b,
            num_workers=0,
        )

        controller_b = VAECheckpointController(
            self.checkpoint_dir
        )

        resume_state = controller_b.resume(
            model=model_b,
            optimizer=optimizer_b,
            train_dataloader=loader_b,
        )

        self.assertEqual(resume_state["start_epoch"], 2)

        train_2_b = train_vae_one_epoch(
            model_b, loader_b, self.criterion,
            optimizer_b, device=self.device,
        )
        val_2_b = validate_vae(
            model_b, loader_b, self.criterion,
            device=self.device,
        )

        # Compare epoch-2 metrics.
        for key in (
            "total_loss",
            "reconstruction_loss",
            "kl_loss",
        ):
            self.assertTrue(
                math.isclose(
                    train_2_a[key],
                    train_2_b[key],
                    rel_tol=1e-6,
                    abs_tol=1e-5,
                ),
                msg=(
                    f"Training metric differs: {key}; "
                    f"A={train_2_a[key]}, B={train_2_b[key]}, "
                    f"absolute_difference={abs(train_2_a[key] - train_2_b[key])}"
                ),
            )

            self.assertTrue(
                math.isclose(
                    val_2_a[key],
                    val_2_b[key],
                    rel_tol=1e-6,
                    abs_tol=1e-5,
                ),
                msg=(
                    f"Validation metric differs: {key}; "
                    f"A={val_2_a[key]}, B={val_2_b[key]}, "
                    f"absolute_difference={abs(val_2_a[key] - val_2_b[key])}"
                ),
            )

        # Compare final model parameters.
        for key, actual in model_b.state_dict().items():
            torch.testing.assert_close(
                actual.detach().cpu(),
                expected_parameters[key],
                rtol=1e-4,
                atol=1e-5,
                msg=lambda message: (
                    f"Parameter mismatch for {key}: {message}"
                ),
            )

        # Compare optimizer state tensors.
        for param_a, param_b in zip(
            model_a.parameters(),
            model_b.parameters(),
        ):
            state_a = optimizer_a.state[param_a]
            state_b = optimizer_b.state[param_b]

            self.assertEqual(state_a.keys(), state_b.keys())

            for state_key in state_a:
                value_a = state_a[state_key]
                value_b = state_b[state_key]

                if isinstance(value_a, torch.Tensor):
                    torch.testing.assert_close(
                        value_a.detach().cpu(),
                        value_b.detach().cpu(),
                        rtol=1e-4,
                        atol=1e-5,
                    )
                else:
                    self.assertEqual(value_a, value_b)

if __name__ == "__main__":
    unittest.main()
