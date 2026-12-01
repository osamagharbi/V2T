import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.workflow import prepare_training, train
from video2telemetry.export import CHANNELS
from video2telemetry.comparison import compare
from video2telemetry.model_registry import model_from_checkpoint, create_model
from video2telemetry.inference import StreamingPredictor


def fixture(root):
    segments = []
    for route, offset in (("train", 1), ("validation", 100), ("test", 10000)):
        cache = root / route
        cache.mkdir()
        np.save(cache / "flow.npy", np.zeros((4, 2, 8, 8), dtype=np.float32))
        np.save(cache / "valid.npy", np.array([True, True, False, True]))
        np.save(cache / "frame_ids.npy", np.arange(5))
        np.save(cache / "timestamps.npy", np.arange(5) * 0.05)
        (cache / "metadata.json").write_text(json.dumps({"video_sha256": route, "weight_sha256": "fixture", "preprocessing": "fixture",
            "flow_units": "pixels_per_second", "height": 8, "width": 8, "max_interval_s": 0.15}))
        np.savez(root / (route + ".npz"), frame_ids=np.arange(5), timestamps=np.arange(5) * 0.05,
                 values=np.full((5, 7), offset, dtype=np.float32), valid=np.ones(5, dtype=bool))
        segments.append({"route_id": route, "segment_id": "0", "flow_cache": route, "labels": route + ".npz", "video_sha256": route})
    manifest = {"split": {name: [name] for name in ("train", "validation", "test")},
                "label_conventions": {"verified_by_operator": True, "coordinate_convention": "fixture",
                                      "acceleration_convention": "fixture", "timing": "fixture", "channels": list(CHANNELS)},
                "segments": segments}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path, manifest


class WorkflowTests(unittest.TestCase):
    def test_isolation_timing_and_invalid_transitions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, manifest = fixture(root)
            datasets, mean, scale, _, _ = prepare_training(path, 3)
            self.assertEqual([len(datasets[x]) for x in ("train", "validation", "test")], [1, 1, 1])
            np.testing.assert_array_equal(mean, np.ones(7))
            np.testing.assert_array_equal(scale, np.ones(7))
            del datasets
            manifest["split"]["test"] = ["train"]
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                prepare_training(path, 3)
            path, manifest = fixture_rewrite(root, manifest)
            with self.assertRaises(ValueError):
                prepare_training(path, 3)

    def test_synthetic_train_and_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = fixture(root)
            kwargs = dict(sequence_length=3, batch_size=1, hidden_size=4, layers=1, seed=4)
            train(path, root / "run", epochs=1, **kwargs)
            history = train(path, root / "run", epochs=2, resume=True, **kwargs)
            self.assertEqual(len(history), 2)
            state = torch.load(root / "run" / "latest.pt", weights_only=True)
            self.assertEqual(state["normalization"]["mean"], [1.] * 7)
            self.assertEqual(state["split"]["test"], ["test"])

    def test_synthetic_held_out_comparison_and_provenance(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = fixture(root)
            train(path, root / "run", sequence_length=3, batch_size=1, hidden_size=4, layers=1, epochs=1)
            checkpoint = root / "run" / "best.pt"
            report = compare(path, checkpoint, stationary_force=[0, 0, 0], batch_size=1)
            self.assertEqual(report["test_windows"], 1)
            self.assertEqual(report["metrics"]["training_mean"]["speed_mps"]["mae"], 9999)
            self.assertEqual(report["metrics"]["stationary"]["speed_mps"]["mae"], 10000)
            self.assertEqual(report["metrics"]["flow_ridge"]["speed_mps"]["mae"], 9999)
            self.assertIsNone(report["metrics"]["model"]["speed_mps"]["correlation"])
            np.savez(root / "test.npz", frame_ids=np.arange(5), timestamps=np.arange(5) * 0.05,
                     values=np.full((5, 7), 3.), valid=np.ones(5, dtype=bool))
            with self.assertRaises(ValueError):
                compare(path, checkpoint, stationary_force=[0, 0, 0])

    def test_prepared_label_metadata_must_match_cache_and_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, manifest = fixture(root)
            labels = root / "train.npz"
            calibration = dict(manifest["label_conventions"])
            metadata = {"labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
                        "video_sha256": "train", "source": {"original_route_id": "train", "segment_id": "0"},
                        "channels": list(CHANNELS), "configuration": calibration}
            sidecar = labels.with_suffix(".json")
            sidecar.write_text(json.dumps(metadata))
            datasets, *_ = prepare_training(path, 3)
            del datasets
            metadata["source"]["original_route_id"] = "wrong-route"
            sidecar.write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                prepare_training(path, 3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_synthetic_cuda_training_workflow(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = fixture(root)
            history = train(path, root / "run", sequence_length=3, batch_size=1,
                            hidden_size=4, layers=1, epochs=1, device="cuda")
            self.assertEqual(history[0]["train"]["samples"], 1)
            state = torch.load(root / "run" / "latest.pt", weights_only=True)
            self.assertEqual(state["config"]["device"], "cuda")

    def test_select_second_model_train_resume_evaluate_and_stream(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = fixture(root)
            opts = dict(sequence_length=3, batch_size=1, model_id="flow_mean")
            train(path, root / "run", epochs=1, **opts)
            train(path, root / "run", epochs=2, resume=True, **opts)
            state = torch.load(root / "run" / "latest.pt", weights_only=True)
            self.assertEqual(state["config"]["model_id"], "flow_mean")
            self.assertEqual(state["config"]["architecture"], {})
            report = compare(path, root / "run" / "best.pt", stationary_force=[0, 0, 0])
            self.assertEqual(report["test_windows"], 1)
            model = model_from_checkpoint(state)
            def flow(a, b, dt):
                return torch.zeros((1, 2, 8, 8), device=a.device)
            predictor = StreamingPredictor(model, flow, state["normalization"]["mean"],
                                           state["normalization"]["scale"], sequence_length=3)
            frame = torch.zeros((1, 3, 8, 8), dtype=torch.uint8)
            self.assertIsNone(predictor.push(frame, 0.))
            self.assertIsNone(predictor.push(frame, .05))
            self.assertEqual(predictor.push(frame, .1).shape, (7,))
            with self.assertRaises(ValueError):
                create_model("missing_model", {})

    def test_select_model_from_training_command(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = fixture(root)
            script = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            result = subprocess.run([sys.executable, str(script), str(path), str(root / "run"),
                                     "--device", "cpu", "--model", "flow_mean", "--sequence-length", "3",
                                     "--batch-size", "1", "--epochs", "1"], capture_output=True, text=True,
                                    env=env, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            state = torch.load(root / "run" / "best.pt", weights_only=True)
            self.assertEqual(state["config"]["model_id"], "flow_mean")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_second_model_cuda_training_and_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = fixture(root)
            train(path, root / "run", sequence_length=3, batch_size=1, model_id="flow_mean", epochs=1, device="cuda")
            report = compare(path, root / "run" / "best.pt", stationary_force=[0, 0, 0], device="cuda")
            self.assertEqual(report["test_windows"], 1)


def fixture_rewrite(root, manifest):
    manifest["split"]["test"] = ["test"]
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    np.savez(root / "validation.npz", frame_ids=np.arange(5), timestamps=np.arange(5) * 0.05 + 0.001,
             values=np.ones((5, 7)), valid=np.ones(5, dtype=bool))
    return path, manifest
