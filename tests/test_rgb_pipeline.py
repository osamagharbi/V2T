import json
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import av
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.comparison import compare
from video2telemetry.inference import predict_frames
from video2telemetry.model_registry import model_from_checkpoint
from video2telemetry.rgb import cache_rgb, RGBPredictor
from video2telemetry.workflow import prepare_training, train
from test_workflow import fixture


def build_rgb_fixture(root):
    path, manifest = fixture(root)
    for entry in manifest["segments"]:
        frames = [(i, i * .05, np.full((10, 12, 3), 20 + i * 5, np.uint8)) for i in range(5)]
        name = entry["route_id"] + "-rgb"
        cache_rgb(iter(frames), root / name, 5, height=8, width=8, video_sha256=entry["video_sha256"])
        entry["rgb_cache"] = name
    path.write_text(json.dumps(manifest))
    return path


class RGBPipelineTests(unittest.TestCase):
    def test_rgb_training_prediction_and_cache_agree(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = build_rgb_fixture(root)
            script_dir = Path(__file__).resolve().parents[1] / "scripts"
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            result = subprocess.run([sys.executable, str(script_dir / "train.py"), str(path), str(root / "run"),
                                     "--device", "cpu", "--model", "rgb_mean", "--sequence-length", "3",
                                     "--batch-size", "1", "--epochs", "1"], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            state = torch.load(root / "run" / "best.pt", weights_only=True)
            self.assertEqual(state["config"]["provenance"]["input_kind"], "rgb")
            report = compare(path, root / "run" / "best.pt", stationary_force=[0, 0, 0])
            self.assertNotIn("flow_ridge", report["metrics"])
            datasets, *_ = prepare_training(path, 3, "rgb")
            cached, _ = datasets["test"][0]
            model = model_from_checkpoint(state).eval()
            norm = state["normalization"]
            with torch.inference_mode():
                expected = model(torch.tensor(cached)[None])[0].numpy() * norm["scale"] + norm["mean"]
            predictor = RGBPredictor(model, norm["mean"], norm["scale"], sequence_length=3, height=8, width=8)
            frames = [(i, i*.05, np.full((10, 12, 3), 20+i*5, np.uint8)) for i in range(3)]
            outputs = list(predict_frames(frames, predictor))
            self.assertIsNone(outputs[0][2])
            self.assertIsNone(outputs[1][2])
            np.testing.assert_allclose(outputs[2][2], expected, atol=1e-6)
            del datasets

    def test_gaps_and_failed_cache_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            frames = [(0, 0., frame), (2, .1, frame), (3, .15, frame)]
            cache_rgb(frames, root / "cache", 3, height=8, width=8, video_sha256="test")
            np.testing.assert_array_equal(np.load(root / "cache" / "valid.npy"), [False, True])
            with self.assertRaises(ValueError):
                cache_rgb(frames[:2], root / "incomplete", 3, height=8, width=8, video_sha256="test")
            self.assertFalse((root / "incomplete").exists())

    def test_prediction_command_uses_real_video_without_raft(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = build_rgb_fixture(root)
            script_dir = Path(__file__).resolve().parents[1] / "scripts"
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            train(path, root / "run", model_id="rgb_mean", sequence_length=3, batch_size=1, epochs=1)
            video = root / "video.mp4"
            with av.open(str(video), "w") as container:
                stream = container.add_stream("mpeg4", rate=10)
                stream.width = stream.height = 32
                stream.pix_fmt = "yuv420p"
                for i in range(5):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 20 + i * 5, np.uint8), format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            generated_cache = root / "generated-cache"
            result = subprocess.run([sys.executable, str(script_dir / "cache_rgb.py"), str(video), str(generated_cache),
                                     "--frame-count", "5", "--height", "8", "--width", "8"],
                                    capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(np.load(generated_cache / "rgb.npy").shape, (5, 3, 8, 8))
            output = root / "predictions.csv"
            script = script_dir / "predict.py"
            result = subprocess.run([sys.executable, str(script), str(video), str(root / "run" / "best.pt"), str(output),
                                     "--device", "cpu", "--camera-assumptions", "synthetic"], capture_output=True,
                                    text=True, env=env, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            with output.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["valid_prediction"] for r in rows], ["0", "0", "1", "1", "1"])
            try:
                import pyarrow.parquet as pq
            except ImportError:
                pq = None
            if pq is not None:
                parquet = root / "predictions.parquet"
                result = subprocess.run([sys.executable, str(script), str(video), str(root / "run" / "best.pt"), str(parquet),
                                         "--device", "cpu", "--camera-assumptions", "synthetic"], capture_output=True,
                                        text=True, env=env, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(pq.read_table(parquet)["valid_prediction"].to_pylist(), [False, False, True, True, True])
            report_path = root / "evaluation.json"
            result = subprocess.run([sys.executable, str(script_dir / "evaluate.py"), str(path), str(root / "run" / "best.pt"),
                                     str(report_path), "--device", "cpu", "--stationary-force", "0", "0", "0"],
                                    capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("flow_ridge", json.loads(report_path.read_text())["metrics"])

    def test_trusted_multistage_plugin_across_cli_processes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = build_rgb_fixture(root)
            plugin = root / "custom_pipeline.py"
            plugin.write_text("from torch import nn\nfrom video2telemetry.model_registry import register_model\n"
                "class Pipeline(nn.Module):\n"
                "    def __init__(self, hidden=4):\n"
                "        super().__init__(); self.extractor = nn.Linear(3, hidden); self.regressor = nn.Linear(hidden, 7)\n"
                "    def forward(self, x):\n"
                "        return self.regressor(self.extractor(x.mean(dim=(1,3,4))).relu())\n"
                "register_model('custom_rgb_pipeline', Pipeline, input_kind='rgb')\n", encoding="utf-8")
            config = root / "config.json"
            config.write_text('{"hidden": 5}', encoding="utf-8")
            scripts = Path(__file__).resolve().parents[1] / "scripts"
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       PYTHONPATH=temp + os.pathsep + os.environ.get("PYTHONPATH", ""))
            def run(args):
                return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, env=env, timeout=60)
            common = [scripts / "train.py", path, root / "run", "--device", "cpu", "--model", "custom_rgb_pipeline",
                      "--model-config", config, "--plugin", "custom_pipeline", "--sequence-length", "3", "--epochs", "1"]
            result = run(common)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = run([*common[:-1], "2", "--resume"])
            self.assertEqual(result.returncode, 0, result.stderr)
            checkpoint = root / "run" / "best.pt"
            report = root / "report.json"
            result = run([scripts / "evaluate.py", path, checkpoint, report, "--stationary-force", "0", "0", "0", "--device", "cpu", "--plugin", "custom_pipeline"])
            self.assertEqual(result.returncode, 0, result.stderr)
            video = root / "video.mp4"
            with av.open(str(video), "w") as container:
                stream = container.add_stream("mpeg4", rate=10)
                stream.width = stream.height = 32
                stream.pix_fmt = "yuv420p"
                for i in range(4):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i*30, np.uint8), format="rgb24")
                    for packet in stream.encode(frame): container.mux(packet)
                for packet in stream.encode(): container.mux(packet)
            args = [scripts / "predict.py", video, checkpoint, root / "predictions.csv", "--device", "cpu", "--camera-assumptions", "synthetic"]
            self.assertNotEqual(run(args).returncode, 0)
            result = run([*args, "--plugin", "custom_pipeline"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "predictions.csv").is_file())
            plugin.write_text(plugin.read_text(encoding="utf-8") + "\n# changed plugin\n", encoding="utf-8")
            changed = [scripts / "predict.py", video, checkpoint, root / "changed.csv", "--device", "cpu",
                       "--camera-assumptions", "synthetic", "--plugin", "custom_pipeline"]
            result = run(changed)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("source hash differs", result.stderr)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_rgb_cuda_training_and_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = build_rgb_fixture(root)
            train(path, root / "run", model_id="rgb_mean", sequence_length=3, batch_size=1, epochs=1, device="cuda")
            state = torch.load(root / "run" / "best.pt", weights_only=True)
            predictor = RGBPredictor(model_from_checkpoint(state), state["normalization"]["mean"],
                                     state["normalization"]["scale"], sequence_length=3, height=8, width=8, device="cuda")
            frame = torch.zeros((1, 3, 10, 12), dtype=torch.uint8)
            for i in range(3):
                result = predictor.push(frame, i*.05)
            self.assertEqual(result.shape, (7,))
