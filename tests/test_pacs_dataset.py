from pathlib import Path
import tempfile
import unittest

from PIL import Image

from src.data.pacs_dataset import (
    PACSDatasetError,
    PACSImageDataset,
    build_lodo_datasets,
    read_official_split,
)


DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
CLASSES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]


class TestPACSDataset(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image_root = self.root / "images"
        self.split_dir = self.root / "splits"
        self.image_root.mkdir()
        self.split_dir.mkdir()

        for domain in DOMAINS:
            for class_name in CLASSES:
                folder = self.image_root / domain / class_name
                folder.mkdir(parents=True)
                image_path = folder / "sample.png"
                Image.new("RGB", (12, 12), (20, 40, 60)).save(image_path)

                for split in ("train", "crossval", "test"):
                    split_file = self.split_dir / f"{domain}_{split}_kfold.txt"
                    with split_file.open("a", encoding="utf-8") as stream:
                        stream.write(
                            f"{domain}/{class_name}/sample.png {CLASSES.index(class_name) + 1}\n"
                        )

    def tearDown(self):
        self.temp.cleanup()

    def test_reads_official_split_and_maps_label(self):
        records = read_official_split(
            domain="photo", split="train", split_directory=self.split_dir,
            image_root=self.image_root, dataset_root=self.root, classes=CLASSES,
        )
        self.assertEqual(len(records), len(CLASSES))
        self.assertEqual(records[0].label, 0)
        self.assertEqual(records[0].domain, "photo")

    def test_dataset_decodes_rgb_image(self):
        records = read_official_split(
            domain="photo", split="train", split_directory=self.split_dir,
            image_root=self.image_root, dataset_root=self.root, classes=CLASSES,
        )
        image, label = PACSImageDataset(records)[0]
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(label, 0)

    def test_label_mismatch_is_rejected(self):
        split_file = self.split_dir / "photo_train_kfold.txt"
        split_file.write_text("photo/dog/sample.png 2\n", encoding="utf-8")
        with self.assertRaises(PACSDatasetError):
            read_official_split(
                domain="photo", split="train", split_directory=self.split_dir,
                image_root=self.image_root, dataset_root=self.root, classes=CLASSES,
            )

    def test_duplicate_path_is_rejected(self):
        split_file = self.split_dir / "photo_train_kfold.txt"
        split_file.write_text(
            "photo/dog/sample.png 1\nphoto/dog/sample.png 1\n", encoding="utf-8"
        )
        with self.assertRaises(PACSDatasetError):
            read_official_split(
                domain="photo", split="train", split_directory=self.split_dir,
                image_root=self.image_root, dataset_root=self.root, classes=CLASSES,
            )

    def test_lodo_uses_only_target_test_split(self):
        # Remove target train/crossval files: LODO construction must still work.
        (self.split_dir / "sketch_train_kfold.txt").unlink()
        (self.split_dir / "sketch_crossval_kfold.txt").unlink()
        datasets = build_lodo_datasets(
            held_out_domain="sketch", domains=DOMAINS, classes=CLASSES,
            split_directory=self.split_dir, image_root=self.image_root,
            dataset_root=self.root,
        )
        self.assertEqual(set(datasets), {"train", "validation", "target_test"})
        self.assertTrue(all(r.domain != "sketch" for r in datasets["train"].records))
        self.assertTrue(all(r.domain != "sketch" for r in datasets["validation"].records))
        self.assertTrue(all(r.domain == "sketch" for r in datasets["target_test"].records))

    def test_unknown_target_domain_is_rejected(self):
        with self.assertRaises(PACSDatasetError):
            build_lodo_datasets(
                held_out_domain="unknown", domains=DOMAINS, classes=CLASSES,
                split_directory=self.split_dir, image_root=self.image_root,
                dataset_root=self.root,
            )


if __name__ == "__main__":
    unittest.main()
