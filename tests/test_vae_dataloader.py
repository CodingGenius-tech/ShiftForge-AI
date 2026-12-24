
from pathlib import Path
import tempfile
import unittest

import torch
from PIL import Image

from src.generative.vae.dataloader import (
    VAELoaderError,
    build_vae_lodo_dataloaders,
)


DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
CLASSES = [
    "dog", "elephant", "giraffe", "guitar",
    "horse", "house", "person",
]


class TestVAEDataloader(unittest.TestCase):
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

                Image.new(
                    "RGB",
                    (32, 32),
                    (20 + class_index * 20, 40, 60),
                ).save(folder / "sample.png")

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

    def build_loaders(self, seed=42):
        return build_vae_lodo_dataloaders(
            held_out_domain="sketch",
            domains=DOMAINS,
            classes=CLASSES,
            split_directory=self.split_dir,
            image_root=self.image_root,
            dataset_root=self.root,
            batch_size=5,
            seed=seed,
            image_size=224,
            num_workers=0,
            pin_memory=False,
        )

    def test_returns_only_train_and_validation_loaders(self):
        loaders = self.build_loaders()

        self.assertEqual(set(loaders), {"train", "validation"})

    def test_train_batch_has_expected_structure(self):
        loaders = self.build_loaders()
        images, labels = next(iter(loaders["train"]))

        self.assertEqual(tuple(images.shape), (5, 3, 224, 224))
        self.assertEqual(tuple(labels.shape), (5,))
        self.assertEqual(images.dtype, torch.float32)
        self.assertTrue(torch.isfinite(images).all())
        self.assertGreaterEqual(images.min().item(), 0.0)
        self.assertLessEqual(images.max().item(), 1.0)

    def test_validation_batch_has_expected_structure(self):
        loaders = self.build_loaders()
        images, labels = next(iter(loaders["validation"]))

        self.assertEqual(tuple(images.shape), (5, 3, 224, 224))
        self.assertEqual(tuple(labels.shape), (5,))
        self.assertEqual(images.dtype, torch.float32)
        self.assertTrue(torch.isfinite(images).all())

    def test_train_loader_uses_shuffle(self):
        loaders = self.build_loaders()

        self.assertTrue(loaders["train"].sampler.__class__.__name__
                        == "RandomSampler")

    def test_validation_loader_does_not_shuffle(self):
        loaders = self.build_loaders()

        self.assertEqual(
            loaders["validation"].sampler.__class__.__name__,
            "SequentialSampler",
        )

    def test_same_seed_reproduces_training_sample_order(self):
        first = self.build_loaders(seed=123)
        second = self.build_loaders(seed=123)

        first_labels = torch.cat(
            [labels for _, labels in first["train"]]
        )
        second_labels = torch.cat(
            [labels for _, labels in second["train"]]
        )

        self.assertTrue(torch.equal(first_labels, second_labels))

    def test_invalid_batch_size_is_rejected(self):
        with self.assertRaises(VAELoaderError):
            build_vae_lodo_dataloaders(
                held_out_domain="sketch",
                domains=DOMAINS,
                classes=CLASSES,
                split_directory=self.split_dir,
                image_root=self.image_root,
                dataset_root=self.root,
                batch_size=0,
                seed=42,
            )

    def test_invalid_worker_configuration_is_rejected(self):
        with self.assertRaises(VAELoaderError):
            build_vae_lodo_dataloaders(
                held_out_domain="sketch",
                domains=DOMAINS,
                classes=CLASSES,
                split_directory=self.split_dir,
                image_root=self.image_root,
                dataset_root=self.root,
                batch_size=5,
                seed=42,
                num_workers=0,
                persistent_workers=True,
            )


if __name__ == "__main__":
    unittest.main()
