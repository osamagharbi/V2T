import json
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.flow_cache import cache_flows
from video2telemetry.dataset import FlowWindowDataset


def fake_flow(first, second, elapsed):
    value = (second.float() - first.float()).mean(dim=1, keepdim=True) / elapsed
    return value.repeat(1, 2, 1, 1)


class CacheTests(unittest.TestCase):
    def test_gap_validity_provenance_and_lazy_loading(self):
        frames = [(i, t, np.full((8, 8, 3), i, dtype=np.uint8)) for i, t in [(2, 0.), (3, .1), (5, .2), (6, .3)]]
        meta = {"weight_sha256": "synthetic", "preprocessing": "fixture", "flow_units": "pixels_per_second"}
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "cache"
            cache_flows(frames, target, 4, fake_flow, height=8, width=8, metadata=meta)
            self.assertEqual(np.load(target / "valid.npy").tolist(), [True, False, True])
            self.assertEqual(np.load(target / "frame_ids.npy").tolist(), [2, 3, 5, 6])
            self.assertEqual(json.loads((target / "metadata.json").read_text(encoding="utf-8"))["valid_transitions"], 2)
            flow = np.load(target / "flow.npy", mmap_mode="r")
            np.testing.assert_allclose(flow[0], 10.)
            with self.assertRaises(ValueError):
                FlowWindowDataset(flow, np.zeros((4, 7)), [True] * 4, [(0, 3)], flow_valid=np.load(target / "valid.npy"))
            flow._mmap.close()
            with self.assertRaises(FileExistsError):
                cache_flows(frames, target, 4, fake_flow, height=8, width=8, metadata=meta)

    def test_failed_cache_is_not_published(self):
        meta = {"weight_sha256": "synthetic", "preprocessing": "fixture", "flow_units": "pixels_per_second"}
        frames = [(0, 0., np.zeros((8, 8, 3), dtype=np.uint8))]
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "cache"
            with self.assertRaises(ValueError):
                cache_flows(frames, target, 2, fake_flow, height=8, width=8, metadata=meta)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
