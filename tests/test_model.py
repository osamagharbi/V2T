import sys
import copy
import tempfile
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.model import FlowGRU
from video2telemetry.training import fit_model, load_checkpoint, run_epoch, save_checkpoint, weighted_huber
from video2telemetry.device import select_device


class ModelTests(unittest.TestCase):
    def test_forward_backward_and_checkpoint_resume(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        model = FlowGRU(hidden_size=8, layers=1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        flow = torch.randn(2, 3, 2, 16, 16)
        targets = torch.randn(2, 7)
        pred = model(flow)
        self.assertEqual(pred.shape, (2, 7))
        loss, channels = weighted_huber(pred, targets)
        self.assertEqual(channels.shape, (7,))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        optimizer.step()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.pt"
            save_checkpoint(path, model, optimizer, epoch=1, config={}, normalization={}, split={}, seed=7)
            restored = FlowGRU(hidden_size=8, layers=1)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            state = load_checkpoint(path, restored, restored_optimizer)
            self.assertEqual(state["epoch"], 1)
            torch.testing.assert_close(model(flow), restored(flow))
            for net, opt in ((model, optimizer), (restored, restored_optimizer)):
                opt.zero_grad()
                weighted_huber(net(flow), targets)[0].backward()
                opt.step()
            torch.testing.assert_close(model(flow), restored(flow))

    def test_rejects_bad_dimensions(self):
        with self.assertRaises(ValueError):
            FlowGRU()(torch.zeros(2, 3, 3, 16, 16))
        with self.assertRaises(ValueError):
            weighted_huber(torch.zeros(2, 6), torch.zeros(2, 6))

    def test_device_selection(self):
        self.assertEqual(select_device("cpu").type, "cpu")
        self.assertEqual(select_device().type, "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))

    def test_epoch_validation_does_not_update_weights(self):
        model = FlowGRU(hidden_size=8, layers=1)
        flow = torch.randn(2, 3, 2, 16, 16)
        labels = torch.randn(2, 7)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        result = run_epoch(model, [(flow, labels)], [0.] * 7, [1.] * 7, optimizer=optimizer)
        self.assertEqual(result['samples'], 2)
        self.assertEqual(len(result['per_channel']), 7)
        saved = [p.detach().clone() for p in model.parameters()]
        run_epoch(model, [(flow, labels)], [0.] * 7, [1.] * 7)
        for old, new in zip(saved, model.parameters()):
            torch.testing.assert_close(old, new)
        with self.assertRaises(ValueError):
            run_epoch(model, [], [0.] * 7, [1.] * 7)

    def test_fit_checkpoints_and_route_isolation(self):
        torch.manual_seed(7)
        net = FlowGRU(hidden_size=8, layers=1)
        batches = [(torch.randn(2, 2, 2, 16, 16), torch.randn(2, 7))]
        with tempfile.TemporaryDirectory() as temp:
            split = {"train": ["route-a"], "validation": ["route-a"], "test": []}
            with self.assertRaises(ValueError):
                fit_model(net, batches, batches, mean=[0.] * 7, scale=[1.] * 7,
                          split=split, output_dir=temp, config={}, epochs=2)
            history = fit_model(net, batches, batches, mean=[0.] * 7, scale=[1.] * 7,
                                split=split, output_dir=temp, config={"model": "fixture"},
                                epochs=2, smoke_test=True)
            self.assertEqual(len(history), 2)
            checkpoint = torch.load(Path(temp) / "latest.pt", weights_only=True)
            self.assertTrue(checkpoint["config"]["smoke_test"])
            self.assertEqual(checkpoint["normalization"]["scale"], [1.] * 7)
            self.assertTrue((Path(temp) / "best.pt").is_file())
            self.assertTrue((Path(temp) / "history.json").is_file())
            with self.assertRaises(FileExistsError):
                fit_model(net, batches, batches, mean=[0.] * 7, scale=[1.] * 7,
                          split=split, output_dir=temp, config={}, smoke_test=True)

    def test_interrupted_fit_resumes_reproducibly(self):
        torch.manual_seed(51)
        original = FlowGRU(hidden_size=8, layers=2, dropout=0.2)
        uninterrupted, resumed = copy.deepcopy(original), copy.deepcopy(original)
        batches = [(torch.randn(2, 2, 2, 16, 16), torch.randn(2, 7))]
        split = {"train": ["a"], "validation": ["b"], "test": ["c"]}
        with tempfile.TemporaryDirectory() as temp:
            full = Path(temp) / "full"
            part = Path(temp) / "part"
            kwargs = dict(mean=[0.] * 7, scale=[1.] * 7, split=split, config={}, seed=9)
            fit_model(uninterrupted, batches, batches, output_dir=full, epochs=2, **kwargs)
            fit_model(resumed, batches, batches, output_dir=part, epochs=1, **kwargs)
            history = fit_model(resumed, batches, batches, output_dir=part, epochs=2, resume=True, **kwargs)
            self.assertEqual(len(history), 2)
            for a, b in zip(uninterrupted.parameters(), resumed.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            with self.assertRaises(ValueError):
                fit_model(resumed, batches, batches, mean=[1.] * 7, scale=[1.] * 7,
                          split=split, config={}, seed=9, output_dir=part, epochs=3, resume=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_gpu_forward_backward(self):
        model = FlowGRU(hidden_size=8, layers=1).to("cuda")
        flow = torch.randn(2, 3, 2, 16, 16, device="cuda")
        target = torch.randn(2, 7, device="cuda")
        loss, _ = weighted_huber(model(flow), target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_gpu_training_epoch(self):
        model = FlowGRU(hidden_size=8, layers=1).to("cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        flow = torch.randn(2, 3, 2, 16, 16)
        labels = torch.randn(2, 7)
        report = run_epoch(model, [(flow, labels)], [0.] * 7, [1.] * 7, device="cuda", optimizer=optimizer)
        self.assertEqual(report["samples"], 2)
        self.assertTrue(torch.isfinite(torch.tensor(report["loss"])))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_gpu_training_resume(self):
        model = FlowGRU(hidden_size=8, layers=1)
        batches = [(torch.randn(2, 2, 2, 16, 16), torch.randn(2, 7))]
        split = {"train": ["a"], "validation": ["b"], "test": ["c"]}
        with tempfile.TemporaryDirectory() as temp:
            kwargs = dict(mean=[0.] * 7, scale=[1.] * 7, split=split, config={},
                          seed=17, output_dir=temp, device="cuda")
            fit_model(model, batches, batches, epochs=1, **kwargs)
            history = fit_model(model, batches, batches, epochs=2, resume=True, **kwargs)
            self.assertEqual([x["epoch"] for x in history], [1, 2])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_gpu_tiny_synthetic_overfit(self):
        # A debugging check on invented examples, never evidence of model accuracy.
        torch.manual_seed(19)
        model = FlowGRU(hidden_size=8, layers=1).to("cuda")
        flow = torch.randn(2, 3, 2, 16, 16, device="cuda")
        target = torch.full((2, 7), 0.3, device="cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        initial = weighted_huber(model(flow), target)[0].item()
        for _ in range(30):
            optimizer.zero_grad()
            loss, _ = weighted_huber(model(flow), target)
            loss.backward()
            optimizer.step()
        final = weighted_huber(model(flow), target)[0].item()
        self.assertLess(final, initial * 0.2)


if __name__ == "__main__":
    unittest.main()
