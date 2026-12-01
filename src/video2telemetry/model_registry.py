"""Explicit registry of trainable flow-window and RGB-window models.

Plugins register factories explicitly; checkpoint contents never import code.
Flow models accept B x T x 2 x H x W pixels/second; RGB models accept
B x T x 3 x H x W floats in [0,1]. Both return B x 7 normalized outputs.
Other input formats require a future adapter.
"""

import importlib
import hashlib
import re
from pathlib import Path

import torch
from torch import nn

from .model import FlowGRU


class FlowMean(nn.Module):
    """Small linear baseline on mean horizontal and vertical flow."""

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(2, 7)

    def forward(self, flow):
        if flow.ndim != 5 or flow.shape[2] != 2 or flow.shape[1] < 1:
            raise ValueError("Expected flow of shape batch, time, 2, height, width")
        return self.head(flow.mean(dim=(1, 3, 4)))


_MODELS = {"flow_gru": FlowGRU, "flow_mean": FlowMean}
_INPUTS = {"flow_gru": "flow", "flow_mean": "flow"}


class RGBMean(nn.Module):
    """Minimal RGB-window telemetry model for exercising the RGB pipeline."""

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 7)

    def forward(self, frames):
        if frames.ndim != 5 or frames.shape[2] != 3 or frames.shape[1] < 2:
            raise ValueError("Expected RGB of shape batch, time, 3, height, width")
        return self.head(frames.mean(dim=(1, 3, 4)))


_MODELS["rgb_mean"] = RGBMean
_INPUTS["rgb_mean"] = "rgb"


def register_model(name, factory, *, input_kind="flow"):
    """Register a trusted user-supplied PyTorch model factory and input kind."""
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("Model ID must contain lowercase letters, digits and underscores")
    if name in _MODELS:
        raise ValueError(f"Model ID already registered: {name}")
    if not callable(factory):
        raise TypeError("Model factory must be callable")
    if input_kind not in ("flow", "rgb"):
        raise ValueError("Supported model inputs are flow and rgb")
    _MODELS[name] = factory
    _INPUTS[name] = input_kind


def load_plugin(module):
    """Execute a user-selected trusted module and return its source identity."""
    if module:
        imported = importlib.import_module(module)
        source = getattr(imported, "__file__", None)
        if not source or not Path(source).is_file():
            raise ValueError("Plugin must have a readable module file")
        digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        return {"module": module, "sha256": digest}
    return None


def verify_plugin(state, identity):
    """Require the same explicit plugin module and source used for training."""
    expected = state["config"].get("plugin")
    if expected is not None and expected != identity:
        raise ValueError("Explicit plugin module or its source hash differs from the checkpoint")


def model_names():
    return tuple(sorted(_MODELS))


def model_input(name):
    if name not in _INPUTS:
        raise ValueError(f"Unknown model {name!r}; register its trusted plugin explicitly")
    return _INPUTS[name]


def create_model(name, config):
    if name not in _MODELS:
        raise ValueError(f"Unknown model {name!r}; register its trusted plugin explicitly")
    if not isinstance(config, dict):
        raise ValueError("Model configuration must be a JSON object")
    model = _MODELS[name](**config)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Model factory must return a torch.nn.Module")
    return model


def model_from_checkpoint(state):
    config = state["config"]
    # Checkpoints predating model IDs are FlowGRU checkpoints.
    model = create_model(config.get("model_id", "flow_gru"), config["architecture"])
    model.load_state_dict(state["model"])
    return model
