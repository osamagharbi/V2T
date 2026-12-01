import csv
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.model import FlowGRU
from video2telemetry.model_registry import FlowMean

spec = importlib.util.spec_from_file_location("predict_command", Path(__file__).resolve().parents[1] / "scripts" / "predict.py")
command = importlib.util.module_from_spec(spec)
spec.loader.exec_module(command)


class PredictCommandTests(unittest.TestCase):
    def test_synthetic_checkpoint_to_video_only_csv(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video, checkpoint, output = root / "video.mp4", root / "model.pt", root / "output.csv"
            video.write_bytes(b"video identity fixture")
            model = FlowGRU(hidden_size=4, layers=1)
            config = {"architecture": {"hidden_size": 4, "layers": 1, "dropout": 0.1}, "provenance": {
                "label_conventions": {"verified_by_operator": True, "coordinate_convention": "fixture", "acceleration_convention": "fixture"},
                "sequence_length": 3, "flow": {"weight_sha256": "fixture", "height": 8, "width": 8,
                "max_interval_s": 0.15, "flow_units": "pixels_per_second",
                "preprocessing": "aspect-preserving bilinear antialias, centered zero pad, RGB [-1,1]"}}}
            torch.save({"model": model.state_dict(), "config": config,
                        "normalization": {"mean": [0.] * 7, "scale": [1.] * 7}}, checkpoint)
            frames = [(i, i * .05, np.zeros((8, 8, 3), dtype=np.uint8)) for i in range(4)]
            def fake_flow(model, a, b, delta, *, height, width):
                return torch.zeros((1, 2, height, width), device=a.device)
            args = ["predict.py", str(video), str(checkpoint), "raft.pt", str(output), "--device", "cpu", "--camera-assumptions", "fixture"]
            with patch.object(sys, "argv", args), patch.object(command, "load_raft", return_value=(None, "fixture")), \
                 patch.object(command, "flow_per_second", side_effect=fake_flow), patch.object(command, "video_frames", return_value=iter(frames)):
                command.main()
            with output.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["valid_prediction"] for row in rows], ["0", "0", "1", "1"])
            self.assertTrue(output.with_suffix(".csv.json").is_file())
            images = root / "images"
            images.mkdir()
            (images / "02.png").write_bytes(b"second")
            (images / "01.png").write_bytes(b"first")
            times = root / "times.npy"
            np.save(times, np.array([0., .05]))
            image_output = root / "image-output.csv"
            args = ["predict.py", str(images), str(checkpoint), "raft.pt", str(image_output), "--device", "cpu",
                    "--camera-assumptions", "fixture", "--images", "--timestamps", str(times)]
            with patch.object(sys, "argv", args), patch.object(command, "load_raft", return_value=(None, "fixture")), \
                 patch.object(command, "flow_per_second", side_effect=fake_flow), \
                 patch.object(command, "image_frames", return_value=iter(frames[:2])) as decode:
                command.main()
            self.assertEqual([p.name for p in decode.call_args.args[0]], ["01.png", "02.png"])
            self.assertTrue(image_output.is_file())
            second = FlowMean()
            config["model_id"] = "flow_mean"
            config["architecture"] = {}
            torch.save({"model": second.state_dict(), "config": config,
                        "normalization": {"mean": [0.] * 7, "scale": [1.] * 7}}, checkpoint)
            second_output = root / "second.csv"
            args = ["predict.py", str(video), str(checkpoint), "raft.pt", str(second_output),
                    "--device", "cpu", "--camera-assumptions", "fixture"]
            with patch.object(sys, "argv", args), patch.object(command, "load_raft", return_value=(None, "fixture")), \
                 patch.object(command, "flow_per_second", side_effect=fake_flow), patch.object(command, "video_frames", return_value=iter(frames)):
                command.main()
            with second_output.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["valid_prediction"] for row in rows], ["0", "0", "1", "1"])
