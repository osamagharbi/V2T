import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.dataset import FlowWindowDataset


class DatasetTests(unittest.TestCase):
    def test_flow_pair_and_last_frame_target(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "flow.npy"
            flow = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(4, 2, 2, 2))
            for i in range(4):
                flow[i] = i
            del flow
            flow = np.load(path, mmap_mode="r")
            labels = np.tile(np.arange(5)[:, None], (1, 7))
            data = FlowWindowDataset(flow, labels, [True] * 5, [(1, 4)], flow_valid=[True] * 4)
            x, y = data[0]
            np.testing.assert_array_equal(x[:, 0, 0, 0], [1, 2])
            np.testing.assert_array_equal(y, [3] * 7)
            x[0] = 100
            self.assertEqual(flow[1, 0, 0, 0], 1)
            del data
            flow._mmap.close()

    def test_rejects_bad_windows_and_labels(self):
        flow = np.zeros((3, 2, 2, 2), dtype=np.float32)
        labels = np.zeros((4, 7), dtype=np.float32)
        with self.assertRaises(ValueError):
            FlowWindowDataset(flow, labels, [True, False, True, True], [(0, 3)], flow_valid=[True] * 3)
        with self.assertRaises(ValueError):
            FlowWindowDataset(flow, labels, [True] * 4, [(0, 3)], flow_valid=[True, False, True])
        labels[2, 0] = np.nan
        with self.assertRaises(ValueError):
            FlowWindowDataset(flow, labels, [True] * 4, [(0, 3)], flow_valid=[True] * 3)


if __name__ == "__main__":
    unittest.main()
