import json
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.synchronization import align_signal
from video2telemetry.splits import fit_normalization, make_splits, route_windows, save_splits


class AlignmentTests(unittest.TestCase):
    def test_constant_signal_gaps_and_boundaries(self):
        t = np.arange(0, 4, .01)
        x = np.ones((len(t), 2)) * [3, -2]
        x[(t >= 1.8) & (t <= 2.2)] = np.nan
        frames = np.arange(0, 4, .05)
        y, valid = align_signal(frames, t, x)
        np.testing.assert_allclose(y[valid], np.tile([3., -2.], (valid.sum(), 1)), atol=1e-10)
        self.assertFalse(valid[0])
        self.assertFalse(valid[np.argmin(abs(frames - 2))])
        self.assertTrue(valid[np.argmin(abs(frames - 1))])
        self.assertTrue(np.isnan(y[~valid]).all())

    def test_high_frequency_attenuated_and_time_used(self):
        t = np.arange(0, 5, .01)
        frames = np.arange(.013, 4.9, .05)
        low = np.sin(2 * np.pi * 1 * t)
        high = np.sin(2 * np.pi * 25 * t)
        y, valid = align_signal(frames, t, np.column_stack((low, high)), taps=101)
        self.assertLess(np.sqrt(np.mean(y[valid, 1] ** 2)), .03)
        self.assertLess(np.sqrt(np.mean((y[valid, 0] - np.sin(2 * np.pi * frames[valid])) ** 2)), .03)

    def test_bad_timestamps_and_filter_rejected(self):
        with self.assertRaises(ValueError):
            align_signal([1, 1], [1, 2], [[1], [2]])
        with self.assertRaises(ValueError):
            align_signal([1, 2], [1, 1], [[1], [2]])
        with self.assertRaises(ValueError):
            align_signal([1, 2], [1, 2], [[1], [2]], cutoff_hz=10)

    def test_route_disjointness_and_train_statistics(self):
        split = make_splits(['r1', 'r2', 'r3', 'r1'], seed=7)
        self.assertEqual(split, make_splits(['r3', 'r1', 'r2'], seed=7))
        self.assertFalse(set(split['train']) & set(split['test']))
        self.assertFalse(set(split['train']) & set(split['validation']))
        self.assertFalse(set(split['test']) & set(split['validation']))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'splits.json'
            save_splits(path, split)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), split)
            with self.assertRaises(FileExistsError):
                save_splits(path, split)
        with self.assertRaises(ValueError):
            make_splits(['r1', 'r2'])
        mean, scale = fit_normalization([[1., 2.], [3., 2.]])
        np.testing.assert_array_equal(mean, [2., 2.])
        np.testing.assert_array_equal(scale, [1., 1.])

    def test_windows_do_not_cross_route_or_missing_frame(self):
        split = {"train": ["a"], "validation": ["b"], "test": ["c"]}
        routes = list("aaaabbbbcccc")
        segments = [0] * 5 + [1] * 7
        frame_ids = [0, 1, 2, 3, 0, 0, 1, 2, 0, 1, 2, 3]
        valid = [True] * 12
        valid[2] = False
        result = route_windows(routes, segments, frame_ids, valid, split, 3)
        self.assertEqual(result["train"], [])
        self.assertEqual(result["validation"], [(5, 8)])
        self.assertEqual(result["test"], [(8, 11), (9, 12)])
        split["test"].append("a")
        with self.assertRaises(ValueError):
            route_windows(routes, segments, frame_ids, valid, split, 3)

    def test_windows_reject_duplicates_and_skip_missing_frame(self):
        split = {"train": ["a"], "validation": ["b"], "test": ["c"]}
        valid = [True] * 4
        with self.assertRaises(ValueError):
            route_windows(['a'] * 4, ['s'] * 4, [0, 1, 1, 2], valid, split, 3)
        windows = route_windows(['a'] * 4, ['s'] * 4, [0, 1, 3, 4], valid, split, 3)
        self.assertEqual(windows['train'], [])


if __name__ == '__main__':
    unittest.main()
