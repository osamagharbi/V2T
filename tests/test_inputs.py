import sys
import tempfile
from pathlib import Path
import unittest

import av
import numpy as np
import csv
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.inputs import image_frames, video_frames
from video2telemetry.inference import StreamingPredictor, predict_to_csv


class ZeroModel(torch.nn.Module):
    def forward(self, flow):
        return torch.zeros((len(flow), 7), device=flow.device)


def zero_flow(first, second, dt):
    return torch.zeros((len(first), 2, *first.shape[-2:]), device=first.device)


class InputTests(unittest.TestCase):
    def test_video_uses_container_pts_or_explicit_times(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.mp4"
            with av.open(str(path), "w") as container:
                stream = container.add_stream("mpeg4", rate=10)
                stream.width = stream.height = 32
                stream.pix_fmt = "yuv420p"
                for level in (20, 100, 220):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), level, dtype=np.uint8), format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            actual = list(video_frames(path))
            np.testing.assert_allclose([row[1] for row in actual], [0., .1, .2])
            explicit = list(video_frames(path, [5., 5.2, 5.3]))
            self.assertEqual([row[1] for row in explicit], [5., 5.2, 5.3])
            predictor = StreamingPredictor(ZeroModel(), zero_flow, [0.] * 7, [1.] * 7, sequence_length=2)
            meta = {k: "fixture" for k in ("model_version", "checkpoint_id", "coordinate_convention", "acceleration_convention", "camera_assumptions", "timing")}
            output = Path(temp) / "out.csv"
            predict_to_csv(video_frames(path), predictor, output, meta)
            with output.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["valid_prediction"] for r in rows], ["0", "1", "1"])
            self.assertEqual([float(r["timestamp_s"]) for r in rows], [0., .1, .2])

    def test_images_require_matching_times_and_keep_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root / "a.png", root / "b.png"]
            for path, value in zip(paths, (0, 200)):
                Image.fromarray(np.full((10, 12, 3), value, dtype=np.uint8)).save(path)
            frames = list(image_frames(paths, [4., 4.12]))
            self.assertEqual([row[1] for row in frames], [4., 4.12])
            self.assertEqual(int(frames[1][2].mean()), 200)
            with self.assertRaises(ValueError):
                list(image_frames(paths, [1.]))
            with self.assertRaises(ValueError):
                list(image_frames(paths, [1., 1.]))


if __name__ == "__main__":
    unittest.main()
