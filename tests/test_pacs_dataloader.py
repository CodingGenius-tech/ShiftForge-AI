
"""Integration tests for PACS DataLoader utilities."""

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import TensorDataset

from src.data.pacs_dataset import PACSImageDataset, PACSSample
from src.data.pacs_dataloader import (
    build_pacs_transforms,
    create_pacs_dataloader,
    create_lodo_dataloaders,
)


class TestPACSTransforms(unittest.TestCase):

    def test_training_and_evaluation_transforms_return_tensors(self):
        train_transform, eval_transform = build_pacs_transforms(32)

        image = Image.new("RGB", (227, 227), color=(120, 80, 40))

        train_tensor = train_transform(image)
        eval_tensor = eval_transform(image)

        self.assertIsInstance(train_tensor, torch.Tensor)
        self.assertIsInstance(eval_tensor, torch.Tensor)

        self.assertEqual(tuple(train_tensor.shape), (3, 32, 32))
        self.assertEqual(tuple(eval_tensor.shape), (3, 32, 32))

        self.assertTrue(torch.isfinite(train_tensor).all())
        self.assertTrue(torch.isfinite(eval_tensor).all())

    def test_evaluation_transform_is_deterministic(self):
        _, eval_transform = build_pacs_transforms(32)

        image = Image.new("RGB", (227, 227), color=(100, 150, 200))

        first = eval_transform(image)
        second = eval_transform(image)

        self.assertTrue(torch.equal(first, second))

    def test_invalid_image_size_is_rejected(self):
        with self.assertRaises(ValueError):
            build_pacs_transforms(0)

        with self.assertRaises(ValueError):
            build_pacs_transforms(32, std=(0.0, 0.2, 0.3))


class TestPACSDataLoader(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)

        self.records = []

        for index in range(10):
            image_path = self.root / f"image_{index}.png"
            Image.new(
                "RGB",
                (32, 32),
                color=(index * 20, 50, 100),
            ).save(image_path)

            self.records.append(
                PACSSample(
                    path=image_path,
                    domain="art_painting",
                    class_name="dog",
                    label=0,
                )
            )

        self.dataset = PACSImageDataset(
            self.records,
            transform=build_pacs_transforms(32)[1],
            return_metadata=True,
        )

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_batch_shapes_labels_and_metadata(self):
        loader = create_pacs_dataloader(
            self.dataset,
            batch_size=4,
            seed=42,
            shuffle=False,
        )

        images, labels, metadata = next(iter(loader))

        self.assertEqual(tuple(images.shape), (4, 3, 32, 32))
        self.assertEqual(tuple(labels.shape), (4,))
        self.assertEqual(labels.dtype, torch.int64)

        self.assertEqual(len(metadata["path"]), 4)
        self.assertEqual(len(metadata["domain"]), 4)
        self.assertEqual(len(metadata["class_name"]), 4)

        self.assertTrue(torch.isfinite(images).all())

    def test_last_batch_is_preserved_by_default(self):
        loader = create_pacs_dataloader(
            self.dataset,
            batch_size=4,
            seed=42,
            shuffle=False,
        )

        batch_sizes = [
            len(labels)
            for _, labels, _ in loader
        ]

        self.assertEqual(batch_sizes, [4, 4, 2])

    def test_same_seed_produces_same_shuffle_order(self):
        simple_dataset = TensorDataset(torch.arange(100))

        loader_one = create_pacs_dataloader(
            simple_dataset,
            batch_size=10,
            seed=123,
            shuffle=True,
        )

        loader_two = create_pacs_dataloader(
            simple_dataset,
            batch_size=10,
            seed=123,
            shuffle=True,
        )

        order_one = torch.cat([
            batch[0] for batch in loader_one
        ])

        order_two = torch.cat([
            batch[0] for batch in loader_two
        ])

        self.assertTrue(torch.equal(order_one, order_two))

    def test_different_seeds_produce_different_shuffle_orders(self):
        simple_dataset = TensorDataset(torch.arange(100))

        loader_one = create_pacs_dataloader(
            simple_dataset,
            batch_size=10,
            seed=123,
            shuffle=True,
        )

        loader_two = create_pacs_dataloader(
            simple_dataset,
            batch_size=10,
            seed=456,
            shuffle=True,
        )

        order_one = torch.cat([
            batch[0] for batch in loader_one
        ])

        order_two = torch.cat([
            batch[0] for batch in loader_two
        ])

        self.assertFalse(torch.equal(order_one, order_two))

    def test_evaluation_loader_preserves_dataset_order(self):
        simple_dataset = TensorDataset(torch.arange(20))

        loader = create_pacs_dataloader(
            simple_dataset,
            batch_size=5,
            seed=42,
            shuffle=False,
        )

        observed = torch.cat([
            batch[0] for batch in loader
        ])

        self.assertTrue(
            torch.equal(observed, torch.arange(20))
        )

    def test_invalid_loader_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            create_pacs_dataloader(
                self.dataset,
                batch_size=0,
                seed=42,
                shuffle=False,
            )

        with self.assertRaises(ValueError):
            create_pacs_dataloader(
                self.dataset,
                batch_size=4,
                seed=-1,
                shuffle=False,
            )

        with self.assertRaises(ValueError):
            create_pacs_dataloader(
                self.dataset,
                batch_size=4,
                seed=42,
                shuffle=False,
                persistent_workers=True,
                num_workers=0,
            )

    def test_lodo_loader_roles_and_order(self):
        datasets = {
            "train": self.dataset,
            "validation": self.dataset,
            "target_test": self.dataset,
        }

        loaders = create_lodo_dataloaders(
            datasets,
            batch_size=4,
            seed=42,
        )

        self.assertEqual(
            set(loaders),
            {"train", "validation", "target_test"},
        )

        self.assertTrue(loaders["train"].sampler.__class__.__name__
                        == "RandomSampler")

        self.assertTrue(
            loaders["validation"].sampler.__class__.__name__
            == "SequentialSampler"
        )

        self.assertTrue(
            loaders["target_test"].sampler.__class__.__name__
            == "SequentialSampler"
        )

    def test_lodo_loader_rejects_missing_dataset_roles(self):
        with self.assertRaises(ValueError):
            create_lodo_dataloaders(
                {"train": self.dataset},
                batch_size=4,
                seed=42,
            )


if __name__ == "__main__":
    unittest.main()
