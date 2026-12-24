import random
import unittest
import numpy as np
import torch
from src.utils.reproducibility import capture_rng_state, restore_rng_state, configure_reproducibility


class TestRNGStateRoundTrip(unittest.TestCase):
    def test_restores_python_numpy_and_torch_sequences(self):
        configure_reproducibility(912)
        state = capture_rng_state()
        expected = (random.random(), float(np.random.rand()), torch.rand(3))
        restore_rng_state(state)
        actual = (random.random(), float(np.random.rand()), torch.rand(3))
        self.assertEqual(expected[0], actual[0])
        self.assertEqual(expected[1], actual[1])
        self.assertTrue(torch.equal(expected[2], actual[2]))

    def test_rejects_incomplete_rng_state(self):
        from src.utils.reproducibility import ReproducibilityError
        with self.assertRaises(ReproducibilityError):
            restore_rng_state({"python": ()})


if __name__ == "__main__":
    unittest.main()
