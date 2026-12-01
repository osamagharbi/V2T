"""Causal sliding-window prediction from RGB frames and their timestamps."""

from collections import deque
import math

import numpy as np
import torch


class StreamingPredictor:
    """Use a fixed flow window, matching independent-window GRU training.

    The supplied flow function receives two BCHW uint8 RGB tensors and the
    elapsed seconds. It must not read telemetry. Each prediction recomputes the
    GRU over the last `sequence_length - 1` flows with a fresh hidden state.
    """

    def __init__(self, model, flow_function, mean, scale, *, sequence_length=16,
                 max_interval_s=0.15, device="cpu"):
        if sequence_length < 2 or not math.isfinite(max_interval_s) or max_interval_s <= 0:
            raise ValueError("Invalid sequence length or frame gap limit")
        self.device = torch.device(device)
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.scale = torch.as_tensor(scale, dtype=torch.float32, device=self.device)
        if (self.mean.shape != (7,) or self.scale.shape != (7,) or not torch.isfinite(self.mean).all()
                or not torch.isfinite(self.scale).all() or (self.scale <= 0).any()):
            raise ValueError("Expected seven finite normalization values and positive scales")
        self.model = model.to(self.device).eval()
        self.flow_function = flow_function
        self.flows = deque(maxlen=sequence_length - 1)
        self.max_interval_s = max_interval_s
        self.previous_frame = None
        self.previous_time = None

    def reset(self):
        """Reset state at a recording boundary or after an unavailable frame."""
        self.flows.clear()
        self.previous_frame = None
        self.previous_time = None

    @torch.inference_mode()
    def push(self, rgb, timestamp_s):
        """Return seven denormalized predictions, or None during warm-up."""
        time = float(timestamp_s)
        if not math.isfinite(time):
            raise ValueError("Frame time must be finite")
        if self.previous_time is not None and time <= self.previous_time:
            raise ValueError("Frame times must be strictly increasing")
        frame = torch.as_tensor(rgb, device=self.device)
        if frame.dtype != torch.uint8 or frame.ndim != 4 or frame.shape[0] != 1 or frame.shape[1] != 3:
            raise ValueError("Expected one BCHW uint8 RGB frame")
        if self.previous_time is not None:
            elapsed = time - self.previous_time
            if elapsed > self.max_interval_s or self.previous_frame.shape != frame.shape:
                self.flows.clear()
            else:
                flow = self.flow_function(self.previous_frame, frame, elapsed)
                if flow.ndim != 4 or flow.shape[0] != 1 or flow.shape[1] != 2 or not torch.isfinite(flow).all():
                    raise ValueError("Flow function returned invalid flow")
                self.flows.append(flow)
        self.previous_frame = frame.clone()
        self.previous_time = time
        if len(self.flows) < self.flows.maxlen:
            return None
        normalized = self.model(torch.stack(tuple(self.flows), dim=1))
        if normalized.shape != (1, 7) or not torch.isfinite(normalized).all():
            raise ValueError("Model returned invalid telemetry")
        return (normalized[0] * self.scale + self.mean).cpu().numpy()


def predict_frames(frames, predictor):
    """Yield original frame ID, timestamp and prediction without telemetry input.

    Input frames must be (id, seconds, HWC RGB uint8). A missing frame ID
    resets the model's flow window; invalid or out-of-order IDs are errors.
    """
    previous_id = None
    previous_time = None
    for frame_id, timestamp, rgb in frames:
        if not isinstance(frame_id, (int, np.integer)) or frame_id < 0:
            raise ValueError("Frame IDs must be nonnegative integers")
        if previous_id is not None:
            if frame_id <= previous_id:
                raise ValueError("Frame IDs must be strictly increasing")
            if frame_id != previous_id + 1:
                predictor.reset()
        timestamp = float(timestamp)
        if not math.isfinite(timestamp) or (previous_time is not None and timestamp <= previous_time):
            raise ValueError("Frame timestamps must be finite and strictly increasing")
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected an HWC uint8 RGB frame")
        # Decode buffers may be read-only or non-contiguous.
        frame = torch.from_numpy(np.array(rgb, copy=True, order="C")).permute(2, 0, 1).unsqueeze(0)
        result = predictor.push(frame, timestamp)
        yield int(frame_id), float(timestamp), result
        previous_id = int(frame_id)
        previous_time = timestamp


def predict_to_csv(frames, predictor, output, metadata):
    """Export video-only predictions, preserving invalid warm-up frames."""
    from .export import export_csv, export_parquet

    ids, timestamps, values, validity = [], [], [], []
    for frame_id, timestamp, prediction in predict_frames(frames, predictor):
        ids.append(frame_id)
        timestamps.append(timestamp)
        validity.append(prediction is not None)
        values.append([float("nan")] * 7 if prediction is None else prediction)
    if not ids:
        raise ValueError("Cannot predict an empty input")
    from pathlib import Path
    suffix = Path(output).suffix.lower()
    if suffix not in (".csv", ".parquet"):
        raise ValueError("Output must be a .csv or .parquet file")
    exporter = export_parquet if suffix == ".parquet" else export_csv
    exporter(output, timestamps, values, validity, metadata, frame_ids=ids)
