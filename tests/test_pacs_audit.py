import tempfile
import unittest
from pathlib import Path

from src.data.pacs_audit import (
    LABEL_TO_CLASS,
    EXPECTED_CLASSES,
    EXPECTED_DOMAINS,
    inspect_directory_structure,
    parse_split_line,
)


class TestPacsAuditHelpers(unittest.TestCase):
    def test_parse_valid_split_line(self):
        self.assertEqual(
            parse_split_line("photo/dog/056_0022.jpg 1"),
            ("photo/dog/056_0022.jpg", "1"),
        )

    def test_parse_blank_line(self):
        self.assertIsNone(parse_split_line("   "))

    def test_parse_malformed_line(self):
        with self.assertRaises(ValueError):
            parse_split_line("photo/dog/056_0022.jpg")

    def test_label_mapping_contains_seven_classes(self):
        self.assertEqual(len(LABEL_TO_CLASS), 7)
        self.assertEqual(LABEL_TO_CLASS["1"], "dog")
        self.assertEqual(LABEL_TO_CLASS["7"], "person")

    def test_directory_structure_detects_missing_class(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for domain in EXPECTED_DOMAINS:
                for class_name in EXPECTED_CLASSES:
                    if not (domain == "photo" and class_name == "house"):
                        (root / domain / class_name).mkdir(parents=True)
            result = inspect_directory_structure(root)
            self.assertEqual(result["missing_class_directories"], ["photo/house"])
            self.assertEqual(result["unexpected_domains"], [])
            self.assertEqual(result["unexpected_class_directories"], [])

    def test_directory_structure_detects_unexpected_domain_and_class(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for domain in EXPECTED_DOMAINS:
                for class_name in EXPECTED_CLASSES:
                    (root / domain / class_name).mkdir(parents=True)
            (root / "unexpected_domain").mkdir()
            (root / "photo" / "unexpected_class").mkdir()
            result = inspect_directory_structure(root)
            self.assertEqual(result["unexpected_domains"], ["unexpected_domain"])
            self.assertEqual(
                result["unexpected_class_directories"], ["photo/unexpected_class"]
            )


if __name__ == "__main__":
    unittest.main()
