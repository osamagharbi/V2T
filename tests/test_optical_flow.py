import sys
from pathlib import Path
import unittest

import torch
from torchvision.models.optical_flow import raft_small

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.optical_flow import flow_per_second, preprocess_rgb


class ConstantFlow(torch.nn.Module):
    def forward(self, first, second):
        return [torch.ones((len(first), 2, *first.shape[-2:]), device=first.device)]


class FlowTests(unittest.TestCase):
    def test_preprocess_and_time_scaling(self):
        frame = torch.full((2, 3, 100, 200), 255, dtype=torch.uint8)
        transformed = preprocess_rgb(frame, height=128, width=128)
        self.assertEqual(tuple(transformed.shape), (2, 3, 128, 128))
        self.assertEqual(float(transformed[0, 0, 0, 0]), -1.0)
        self.assertEqual(float(transformed[0, 0, 64, 64]), 1.0)
        flow = flow_per_second(ConstantFlow(), frame, frame, [0.1, 0.2], height=128, width=128)
        torch.testing.assert_close(flow[:, 0, 64, 64], torch.tensor([10., 5.]))
        with self.assertRaises(ValueError):
            flow_per_second(ConstantFlow(), frame, frame, 0, height=128, width=128)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_untrained_raft_cuda_shape(self):
        # Random weights validate only execution and dimensions, not optical flow quality.
        model = raft_small(weights=None, progress=False).eval().to("cuda")
        frame = torch.zeros(1, 3, 128, 128, device="cuda")
        with torch.inference_mode():
            flow = model(frame, frame, num_flow_updates=1)[-1]
        self.assertEqual(tuple(flow.shape), (1, 2, 128, 128))
        self.assertTrue(torch.isfinite(flow).all().item())


if __name__ == "__main__":
    unittest.main()
