from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.model_registry import create_model, load_plugin, model_from_checkpoint


class ModelRegistryTests(unittest.TestCase):
    def test_explicit_user_module_and_checkpoint_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "fixture_v2t_plugin.py").write_text(
                "from torch import nn\n"
                "from video2telemetry.model_registry import register_model\n"
                "class Net(nn.Module):\n"
                "    def __init__(self, value=2):\n"
                "        super().__init__(); self.head = nn.Linear(2, 7); self.value = value\n"
                "    def forward(self, x):\n"
                "        return self.head(x.mean(dim=(1,3,4))) * self.value\n"
                "register_model('fixture_plugin', Net)\n", encoding="utf-8")
            sys.path.insert(0, temp)
            try:
                load_plugin("fixture_v2t_plugin")
                original = create_model("fixture_plugin", {"value": 3})
                state = {"config": {"model_id": "fixture_plugin", "architecture": {"value": 3}},
                         "model": original.state_dict()}
                loaded = model_from_checkpoint(state)
                x = torch.randn(2, 3, 2, 8, 8)
                torch.testing.assert_close(original(x), loaded(x))
            finally:
                sys.path.remove(temp)
