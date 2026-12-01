import sys
import csv
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.inference import StreamingPredictor, predict_frames, predict_to_csv
from video2telemetry.model import FlowGRU


class DummyModel(torch.nn.Module):
    def forward(self, flow):
        return flow.mean(dim=(1, 2, 3, 4))[:, None].expand(-1, 7)


def dummy_flow(previous, current, dt):
    difference = (current.float() - previous.float()).mean(dim=1, keepdim=True)
    return difference.repeat(1, 2, 1, 1) / dt


class StreamingTests(unittest.TestCase):
    def test_warmup_scaling_gap_and_order(self):
        model = StreamingPredictor(DummyModel(), dummy_flow, [1.] * 7, [2.] * 7, sequence_length=3)
        frame = lambda x: torch.full((1, 3, 2, 2), x, dtype=torch.uint8)
        self.assertIsNone(model.push(frame(0), 0.))
        self.assertIsNone(model.push(frame(1), .1))
        np.testing.assert_allclose(model.push(frame(2), .2), [21.] * 7)
        self.assertIsNone(model.push(frame(3), 1.))
        self.assertIsNone(model.push(frame(4), 1.1))
        self.assertIsNotNone(model.push(frame(5), 1.2))
        with self.assertRaises(ValueError):
            model.push(frame(6), 1.2)
        model.reset()
        self.assertIsNone(model.push(frame(8), 0.))

    def test_future_changes_do_not_affect_previous_prediction(self):
        def prefix(future):
            predictor = StreamingPredictor(DummyModel(), dummy_flow, [0.] * 7, [1.] * 7, sequence_length=2)
            predictor.push(torch.zeros(1, 3, 2, 2, dtype=torch.uint8), 0.)
            output = predictor.push(torch.ones(1, 3, 2, 2, dtype=torch.uint8), .1)
            predictor.push(torch.full((1, 3, 2, 2), future, dtype=torch.uint8), .2)
            return output
        np.testing.assert_array_equal(prefix(2), prefix(200))

    def test_sliding_stream_matches_direct_window(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                torch.manual_seed(6)
                net = FlowGRU(hidden_size=8, layers=1).to(device).eval()
                predictor = StreamingPredictor(net, dummy_flow, [0.] * 7, [1.] * 7,
                                               sequence_length=3, device=device)
                frames = [torch.full((1, 3, 16, 16), n, dtype=torch.uint8, device=device) for n in (1, 2, 4)]
                predictor.push(frames[0], 0.)
                predictor.push(frames[1], .1)
                actual = predictor.push(frames[2], .2)
                with torch.inference_mode():
                    window = torch.stack((dummy_flow(frames[0], frames[1], .1),
                                          dummy_flow(frames[1], frames[2], .1)), dim=1)
                    expected = net(window)[0].cpu().numpy()
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    def test_missing_frame_id_resets_and_preserves_ids(self):
        predictor = StreamingPredictor(DummyModel(), dummy_flow, [0.] * 7, [1.] * 7, sequence_length=2)
        frames = [(i, t, np.full((2, 2, 3), i, dtype=np.uint8)) for i, t in [(5, 0.), (6, .1), (8, .2), (9, .3)]]
        rows = list(predict_frames(frames, predictor))
        self.assertEqual([row[0] for row in rows], [5, 6, 8, 9])
        self.assertEqual([row[2] is not None for row in rows], [False, True, False, True])

    def test_video_only_predictions_export_warmup_and_ids(self):
        predictor = StreamingPredictor(DummyModel(), dummy_flow, [0.] * 7, [1.] * 7, sequence_length=2)
        frames = [(i, t, np.full((2, 2, 3), i, dtype=np.uint8)) for i, t in [(5, 0.), (6, .1)]]
        metadata = {k: "test fixture" for k in ("model_version", "checkpoint_id", "coordinate_convention", "acceleration_convention", "camera_assumptions", "timing")}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.csv"
            predict_to_csv(frames, predictor, path, metadata)
            with path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["frame_id"] for r in rows], ["5", "6"])
            self.assertEqual([r["valid_prediction"] for r in rows], ["0", "1"])


if __name__ == "__main__":
    unittest.main()
