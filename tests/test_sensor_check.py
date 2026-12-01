import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.sensor_check import compare_speed_derivative


class SensorCheckTests(unittest.TestCase):
    def test_recovers_synthetic_delay_and_keeps_gaps_separate(self):
        t = np.arange(0., 20., .05)
        speed = np.sin(t)
        acceleration = np.column_stack((np.cos(t - .2), np.zeros_like(t), -np.cos(t - .2)))
        valid = np.ones(len(t), dtype=bool)
        valid[180:220] = False
        report = compare_speed_derivative(t, speed, acceleration, valid, max_lag_s=.5)
        self.assertEqual(report["contiguous_runs"], 2)
        self.assertAlmostEqual(report["axes"][0]["largest_absolute_correlation"]["lag_s"], .2)
        self.assertGreater(report["axes"][0]["largest_absolute_correlation"]["correlation"], .999)
        self.assertLess(report["axes"][2]["largest_absolute_correlation"]["correlation"], -.999)
        self.assertIsNone(report["axes"][1]["largest_absolute_correlation"])

    def test_rejects_nonmonotonic_time(self):
        with self.assertRaises(ValueError):
            compare_speed_derivative([0, 1, 2, 2, 4], np.zeros(5), np.zeros((5, 3)), np.ones(5, bool))

    def test_does_not_mutate_validity_input(self):
        t = np.arange(20.) * .05
        speed = np.sin(t)
        acceleration = np.zeros((20, 3))
        acceleration[2, 0] = np.nan
        valid = np.ones(20, dtype=bool)
        compare_speed_derivative(t, speed, acceleration, valid)
        self.assertTrue(valid.all())
