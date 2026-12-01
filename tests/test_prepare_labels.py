import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.prepare_labels import prepare_labels


def write_array(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.save(f, data, allow_pickle=False)


def make_segment(root):
    segment = root / "segment"
    segment.mkdir()
    (segment / "video.hevc").write_bytes(b"video identity fixture")
    (segment / "v2t-source.json").write_text(json.dumps({"original_route_id": "fixture", "segment_id": "0"}))
    write_array(segment / "global_pose" / "frame_times", np.arange(0., 4., .1))
    t = np.arange(0., 4., .05)
    for category, name, vector in (("CAN", "speed", [2]), ("IMU", "accelerometer", [1, 2, 3]), ("IMU", "gyro", [4, 5, 6])):
        path = segment / "processed_log" / category / name
        write_array(path / "t", t)
        write_array(path / "value", np.tile(vector, (len(t), 1)).astype(float))
    return segment


def configuration():
    return {"verified_by_operator": True, "coordinate_convention": "synthetic", "acceleration_convention": "synthetic",
            "timing": "synthetic", "sensor_to_vehicle_rotation": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
            "unit_scales": {"speed": 2, "accelerometer": 1, "gyro": .1},
            "clock_offsets_s": {"speed": 0, "accelerometer": 0, "gyro": 0},
            "filter": {"cutoff_hz": 1, "output_rate_hz": 10, "max_gap_s": .1, "taps": 5}}


class PrepareLabelTests(unittest.TestCase):
    def test_alignment_calibration_and_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            segment = make_segment(root)
            output = root / "labels.npz"
            metadata = prepare_labels(segment, output, configuration())
            with np.load(output, allow_pickle=False) as data:
                self.assertEqual(len(data["frame_ids"]), 40)
                self.assertGreater(int(data["valid"].sum()), 0)
                np.testing.assert_allclose(data["values"][data["valid"]][0], [4, 1, -2, -3, .4, -.5, -.6], atol=1e-10)
                self.assertTrue(np.isnan(data["values"][~data["valid"]]).all())
            self.assertTrue(metadata["filter_uses_future_sensor_samples"])
            self.assertEqual(len(metadata["video_sha256"]), 64)
            self.assertTrue(output.with_suffix(".json").is_file())
            with self.assertRaises(FileExistsError):
                prepare_labels(segment, output, configuration())

    def test_rejects_unverified_and_invalid_rotation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            segment = make_segment(root)
            config = configuration()
            config["verified_by_operator"] = False
            with self.assertRaises(ValueError):
                prepare_labels(segment, root / "labels.npz", config)
            config["verified_by_operator"] = True
            config["sensor_to_vehicle_rotation"] = [[1, 0, 0], [0, 1, 0], [0, 0, -1]]
            with self.assertRaises(ValueError):
                prepare_labels(segment, root / "labels.npz", config)
            self.assertFalse((root / "labels.npz").exists())
