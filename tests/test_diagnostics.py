import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.diagnostics import _runs, create_diagnostic


def save(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.save(f, values, allow_pickle=False)


class DiagnosticTests(unittest.TestCase):
    def test_runs_break_at_missing_values_and_gaps(self):
        times = np.array([0., .05, .1, .4, .45, .5])
        values = np.array([1., np.nan, 2., 3., 4., 5.])
        self.assertEqual([x.tolist() for x in _runs(times, values, .1)], [[0], [2], [3, 4, 5]])

    def test_create_svg_and_reference_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            segment = root / "segment"
            times = np.arange(0., 10., .01)
            frames = np.arange(0., 10., .05)
            save(segment / "global_pose" / "frame_times", frames)
            for category, name, vector in (("CAN", "speed", [20]), ("IMU", "accelerometer", [0, 0, -9.8]),
                                           ("IMU", "gyro", [0, 0, .1])):
                path = segment / "processed_log" / category / name
                save(path / "t", times)
                save(path / "value", np.tile(vector, (len(times), 1)))
            output = root / "alignment.svg"
            report = create_diagnostic(segment, output)
            self.assertGreater(report["valid_frames"], 100)
            self.assertFalse(report["verified_vehicle_labels"])
            self.assertAlmostEqual(report["accelerometer_magnitude_median_raw_units"], 9.8)
            self.assertEqual(ET.parse(output).getroot().tag, "{http://www.w3.org/2000/svg}svg")
            self.assertEqual(json.loads(output.with_suffix(".json").read_text())["frames"], len(frames))
            with self.assertRaises(ValueError):
                create_diagnostic(segment, output)
