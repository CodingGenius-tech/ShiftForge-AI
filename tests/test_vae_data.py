
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from src.generative.vae.data import (
    VAEDataError,
    build_vae_transforms,
    build_vae_lodo_datasets,
)


DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
CLASSES = [
    "dog", "elephant", "giraffe", "guitar",
    "horse", "house", "person",
]


class TestVAEData(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image_root = self.root / "images"
        self.split_dir = self.root / "splits"

        self.image_root.mkdir()
        self.split_dir.mkdir()

        for domain in DOMAINS:
            for class_index, class_name in enumerate(CLASSES):
                folder = self.image_root / domain / class_name
                folder.mkdir(parents=True)

                image_path = folder / "sample.png"
                Image.new(
                    "RGB",
                    (32, 32),
                    (20 + class_index * 20, 40, 60),
                ).save(image_path)

                for split in ("train", "crossval", "test"):
                    split_file = (
                        self.split_dir
                        / f"{domain}_{split}_kfold.txt"
                    )

                    with split_file.open(
                        "a", encoding="utf-8"
                    ) as stream:
                        stream.write(
                            f"{domain}/{class_name}/sample.png "
                            f"{class_index + 1}\n"
                        )

    def tearDown(self):
        self.temp.cleanup()

    def test_train_transform_returns_rgb_tensor_in_range(self):
        train_transform, _ = build_vae_transforms(224)

        image = Image.new("RGB", (32, 32), (100, 120, 140))
        tensor = train_transform(image)

        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertGreaterEqual(tensor.min().item(), 0.0)
        self.assertLessEqual(tensor.max().item(), 1.0)

    def test_validation_transform_returns_rgb_tensor_in_range(self):
        _, validation_transform = build_vae_transforms(224)

        image = Image.new("RGB", (32, 32), (100, 120, 140))
        tensor = validation_transform(image)

        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertGreaterEqual(tensor.min().item(), 0.0)
        self.assertLessEqual(tensor.max().item(), 1.0)

    def test_validation_transform_is_deterministic(self):
        _, validation_transform = build_vae_transforms(224)

        image = Image.new("RGB", (32, 32), (100, 120, 140))

        first = validation_transform(image)
        second = validation_transform(image)

        self.assertTrue(torch.equal(first, second))

    def test_transform_does_not_apply_imagenet_normalization(self):
        _, validation_transform = build_vae_transforms(224)

        image = Image.new("RGB", (32, 32), (128, 128, 128))
        tensor = validation_transform(image)

        expected = 128.0 / 255.0

        self.assertAlmostEqual(
            tensor[0, 100, 100].item(),
            expected,
            places=5,
        )

    def test_lodo_builds_only_train_and_validation(self):
        datasets = build_vae_lodo_datasets(
            held_out_domain="sketch",
            domains=DOMAINS,
            classes=CLASSES,
            split_directory=self.split_dir,
            image_root=self.image_root,
            dataset_root=self.root,
        )

        self.assertEqual(set(datasets), {"train", "validation"})

        self.assertTrue(
            all(
                record.domain != "sketch"
                for record in datasets["train"].records
            )
        )

        self.assertTrue(
            all(
                record.domain != "sketch"
                for record in datasets["validation"].records
            )
        )

        self.assertEqual(len(datasets["train"]), 21)
        self.assertEqual(len(datasets["validation"]), 21)

    def test_target_domain_split_files_are_never_required(self):
        for split in ("train", "crossval", "test"):
            target_file = (
                self.split_dir / f"sketch_{split}_kfold.txt"
            )
            target_file.unlink()

        datasets = build_vae_lodo_datasets(
            held_out_domain="sketch",
            domains=DOMAINS,
            classes=CLASSES,
            split_directory=self.split_dir,
            image_root=self.image_root,
            dataset_root=self.root,
        )

        self.assertEqual(set(datasets), {"train", "validation"})

    def test_unknown_target_domain_is_rejected(self):
        with self.assertRaises(VAEDataError):
            build_vae_lodo_datasets(
                held_out_domain="unknown",
                domains=DOMAINS,
                classes=CLASSES,
                split_directory=self.split_dir,
                image_root=self.image_root,
                dataset_root=self.root,
            )

    def test_invalid_image_size_is_rejected(self):
        for invalid_size in (0, -224, 225, True):
            with self.subTest(image_size=invalid_size):
                with self.assertRaises(VAEDataError):
                    build_vae_transforms(invalid_size)


if __name__ == "__main__":
    unittest.main()
