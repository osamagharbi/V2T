"""Lazy temporal windows over per-segment flow and synchronized labels."""

import numpy as np
from torch.utils.data import Dataset


class FlowWindowDataset(Dataset):
    """Use flow[k] for the transition frame k -> k+1 and label the last frame.

    `flows` may be a NumPy memory map. Each provided (start, stop) interval is
    half-open in frame coordinates and must already be route/segment-safe.
    Invalid labels are rejected rather than silently used for supervision.
    """

    def __init__(self, flows, labels, valid, windows, *, flow_valid):
        self.flows = flows
        self.labels = np.asarray(labels)
        self.valid = np.asarray(valid, dtype=bool)
        self.flow_valid = np.asarray(flow_valid, dtype=bool)
        self.windows = list(windows)
        if (len(flows.shape) != 4 or flows.shape[1] != 2 or self.labels.ndim != 2
                or self.labels.shape[1] != 7 or len(flows) + 1 != len(self.labels)
                or self.valid.shape != (len(self.labels),) or self.flow_valid.shape != (len(flows),)):
            raise ValueError("Expected N-1 flow fields and N seven-channel frame labels")
        for start, stop in self.windows:
            if not (0 <= start < stop <= len(self.labels) and stop - start >= 2):
                raise ValueError("Window is outside the segment or too short")
            if not self.valid[start:stop].all():
                raise ValueError("Window contains invalid frames")
            if not self.flow_valid[start:stop - 1].all():
                raise ValueError("Window contains invalid flow transitions")
            if not np.isfinite(self.labels[stop - 1]).all():
                raise ValueError("Window target is not finite")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        start, stop = self.windows[index]
        flow = np.asarray(self.flows[start:stop - 1], dtype=np.float32)
        if not np.isfinite(flow).all():
            raise ValueError("Window contains invalid flow")
        # Return independent writable arrays, including for read-only memmaps.
        return flow.copy(), np.asarray(self.labels[stop - 1], dtype=np.float32).copy()


class RGBWindowDataset(Dataset):
    """Use N cached RGB frames and label the last frame in each valid window."""

    def __init__(self, frames, labels, valid, windows, *, transition_valid):
        self.frames, self.labels = frames, np.asarray(labels)
        self.valid = np.asarray(valid, dtype=bool)
        self.transition_valid = np.asarray(transition_valid, dtype=bool)
        self.windows = list(windows)
        if (len(frames.shape) != 4 or frames.shape[1] != 3 or frames.dtype != np.uint8
                or self.labels.shape != (len(frames), 7) or self.valid.shape != (len(frames),)
                or self.transition_valid.shape != (len(frames)-1,)):
            raise ValueError("Expected N uint8 RGB frames and N seven-channel frame labels")
        for start, stop in self.windows:
            if (not 0 <= start < stop <= len(frames) or stop-start < 2 or not self.valid[start:stop].all()
                    or not self.transition_valid[start:stop-1].all() or not np.isfinite(self.labels[stop-1]).all()):
                raise ValueError("Invalid RGB window or target")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        start, stop = self.windows[index]
        return np.asarray(self.frames[start:stop], dtype=np.float32) / 255., np.asarray(self.labels[stop-1], dtype=np.float32).copy()
