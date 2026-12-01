import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.coordinates import FRD_TO_FLU, rotate_vectors


class CoordinateTests(unittest.TestCase):
    def test_frd_to_flu_and_round_trip(self):
        samples = np.array([[1., 2., 3.], [-3., 5., -9.]])
        converted = rotate_vectors(samples, FRD_TO_FLU)
        np.testing.assert_array_equal(converted, [[1., -2., -3.], [-3., -5., 9.]])
        np.testing.assert_array_equal(rotate_vectors(converted, FRD_TO_FLU.T), samples)

    def test_rejects_reflections_and_invalid_rotations(self):
        for matrix in (np.diag([1., 1., -1.]), np.eye(3) * 2, np.full((3, 3), np.nan)):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                rotate_vectors([[1, 2, 3]], matrix)


if __name__ == "__main__":
    unittest.main()
