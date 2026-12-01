import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.raw_sensor_audit import compare_accelerometers


class RawSensorAuditTests(unittest.TestCase):
    def test_signed_permutation_and_timestamp_matching(self):
        rng = np.random.default_rng(12)
        values = rng.normal(size=(20, 3))
        times = np.arange(20) * .01
        report = compare_accelerometers(times, values, times + 1e-8, -values[:, [2, 1, 0]])
        self.assertEqual(report["matched_samples"], 20)
        self.assertEqual(report["output_axis_from_raw_axis"], [2, 1, 0])
        self.assertEqual(report["output_signs"], [-1, -1, -1])
        self.assertEqual(report["max_abs_difference"], 0)

    def test_bad_timestamps_and_nonunique_matches_rejected(self):
        t = np.arange(5) * .1
        x = np.arange(15).reshape(5, 3)
        with self.assertRaises(ValueError):
            compare_accelerometers(t, x, [0., 0., .1, .2, .3], x)
        with self.assertRaises(ValueError):
            compare_accelerometers(t, x, t + 10., x)
