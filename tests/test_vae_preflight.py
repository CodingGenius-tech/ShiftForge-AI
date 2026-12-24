
import unittest

from src.generative.vae.preflight import (
    VAEPreflightError,
    _bytes_to_mib,
    _validate_batch_sizes,
)


class TestVAEPreflight(unittest.TestCase):

    def test_valid_batch_sizes(self):
        self.assertEqual(
            _validate_batch_sizes((1, 2, 4)),
            (1, 2, 4),
        )

    def test_single_batch_size(self):
        self.assertEqual(
            _validate_batch_sizes((1,)),
            (1,),
        )

    def test_empty_batch_sizes_rejected(self):
        with self.assertRaises(VAEPreflightError):
            _validate_batch_sizes(())

    def test_zero_batch_size_rejected(self):
        with self.assertRaises(VAEPreflightError):
            _validate_batch_sizes((1, 0, 4))

    def test_negative_batch_size_rejected(self):
        with self.assertRaises(VAEPreflightError):
            _validate_batch_sizes((1, -2, 4))

    def test_boolean_batch_size_rejected(self):
        with self.assertRaises(VAEPreflightError):
            _validate_batch_sizes((1, True, 4))

    def test_non_integer_batch_size_rejected(self):
        with self.assertRaises(VAEPreflightError):
            _validate_batch_sizes((1, 2.5, 4))

    def test_duplicate_batch_sizes_rejected(self):
        with self.assertRaises(VAEPreflightError):
            _validate_batch_sizes((1, 2, 2))

    def test_unsorted_batch_sizes_rejected(self):
        with self.assertRaises(VAEPreflightError):
            _validate_batch_sizes((1, 4, 2))

    def test_string_batch_sizes_rejected(self):
        with self.assertRaises(VAEPreflightError):
            _validate_batch_sizes("124")

    def test_bytes_to_mib(self):
        self.assertEqual(_bytes_to_mib(1024 ** 2), 1.0)

    def test_bytes_to_mib_rounding(self):
        self.assertEqual(
            _bytes_to_mib(1024 ** 2 + 512),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
