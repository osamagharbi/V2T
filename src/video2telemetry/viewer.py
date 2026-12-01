"""Local frame-indexed video and telemetry inspection without model inference."""

import csv
import math
from pathlib import Path

import av
import numpy as np

from .export import CHANNELS


def load_records(path):
    """Read V2T CSV or Parquet predictions with strict frame/time validation."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError("Reading Parquet requires pyarrow") from exc
        rows = pq.read_table(path).to_pylist()
    else:
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Telemetry file is empty")
    result = []
    for row in rows:
        frame_id, t = int(row["frame_id"]), float(row["timestamp_s"])
        flag = str(row["valid_prediction"]).lower()
        if flag not in ("true", "false", "1", "0"):
            raise ValueError("Invalid prediction validity")
        valid = flag in ("true", "1")
        values = np.array([float(row[k]) if valid else np.nan for k in CHANNELS])
        if frame_id < 0 or not math.isfinite(t) or valid and not np.isfinite(values).all():
            raise ValueError("Invalid telemetry record")
        if result and (frame_id <= result[-1][0] or t <= result[-1][1]):
            raise ValueError("Frame IDs and timestamps must increase")
        result.append((frame_id, t, values, valid))
    return result


def align_reference(predictions, reference, *, tolerance_s=1e-6):
    """Match references on both frame ID and timestamp, rejecting mismatches."""
    lookup = {row[0]: row for row in reference}
    matched = []
    for frame_id, time, _, _ in predictions:
        row = lookup.get(frame_id)
        if row is not None and abs(row[1] - time) > tolerance_s:
            raise ValueError(f"Reference timestamp differs at frame {frame_id}")
        matched.append(row)
    return matched


class VideoReader:
    """Decode forward by frame ID; restart for backward seeking, with bounded RAM."""

    def __init__(self, path):
        self.path = Path(path)
        self.container = None
        self.index = -1
        self.frame = None
        self._open()

    def _open(self):
        if self.container is not None:
            self.container.close()
        self.container = av.open(str(self.path))
        self.iterator = iter(self.container.decode(video=0))
        self.index, self.frame = -1, None

    def get(self, frame_id):
        if frame_id < 0:
            raise ValueError("Frame ID must be nonnegative")
        if frame_id < self.index:
            self._open()
        while self.index < frame_id:
            frame = next(self.iterator, None)
            if frame is None:
                raise ValueError(f"Video ends before frame {frame_id}")
            if frame.is_corrupt:
                raise ValueError(f"Corrupt video frame {self.index + 1}")
            self.frame = frame.to_image()
            self.index += 1
        return self.frame

    def close(self):
        self.container.close()


def launch(video, prediction_file, reference_file=None):
    """Show synchronized video, values and selected-channel plots with Tk."""
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    records = load_records(prediction_file)
    refs = align_reference(records, load_records(reference_file)) if reference_file else [None] * len(records)
    video_reader = VideoReader(video)
    window = tk.Tk()
    window.title("Video2Telemetry viewer")
    state = {"index": 0, "playing": False, "photo": None, "timer": None}
    image = ttk.Label(window)
    image.pack()
    status = ttk.Label(window, text="")
    status.pack()
    details = ttk.Label(window, font=("Consolas", 10), justify="left")
    details.pack()
    summary = ttk.Label(window, text="")
    summary.pack()
    graph = tk.Canvas(window, width=900, height=180, bg="white")
    graph.pack(fill="x")
    controls = ttk.Frame(window)
    controls.pack(fill="x")
    selected = tk.StringVar(value=CHANNELS[0])
    ttk.Combobox(controls, textvariable=selected, values=CHANNELS, state="readonly", width=28).pack(side="right")
    slider = tk.Scale(window, from_=0, to=len(records)-1, orient="horizontal", showvalue=False)
    slider.pack(fill="x")

    def draw_plot():
        graph.delete("all")
        axis = CHANNELS.index(selected.get())
        series = [(r[1], r[2][axis]) for r in records if r[3]]
        reference = [(r[1], r[2][axis]) for r in refs if r is not None and r[3]]
        all_values = [v for _, v in series + reference]
        if not all_values:
            summary.configure(text="No valid data available for this channel")
            return
        low, high = min(all_values), max(all_values)
        if high == low:
            low, high = low-1, high+1
        t0, t1 = records[0][1], records[-1][1]
        span = max(t1-t0, 1e-9)
        def line(rows, color):
            points, last_id = [], None
            def flush():
                if len(points) >= 4:
                    graph.create_line(*points, fill=color)
            for row in rows:
                if row is None or not row[3] or last_id is not None and row[0] != last_id+1:
                    flush()
                    points = []
                if row is None or not row[3]:
                    last_id = None
                    continue
                points.extend((20+860*(row[1]-t0)/span, 160-140*(row[2][axis]-low)/(high-low)))
                last_id = row[0]
            flush()
        line(records, "#1768c4")
        line(refs, "#db5b24")
        errors = [p[2][axis]-r[2][axis] for p, r in zip(records, refs) if p[3] and r is not None and r[3]]
        summary.configure(text=(f"{selected.get()}: {len(errors)} paired samples; MAE {np.mean(np.abs(errors)):.4g}; RMSE {np.sqrt(np.mean(np.square(errors))):.4g}"
                                if errors else "No aligned reference available for aggregate metrics"))
        x = 20 + 860*(records[state["index"]][1]-t0)/span
        graph.create_line(x, 10, x, 165, fill="#202020")
        graph.create_text(25, 5, anchor="nw", text=f"{selected.get()}  blue: prediction  orange: reference")

    def show(index):
        index = max(0, min(len(records)-1, int(index)))
        state["index"] = index
        frame_id, time, prediction, valid = records[index]
        frame = video_reader.get(frame_id)
        frame.thumbnail((900, 500))
        state["photo"] = ImageTk.PhotoImage(frame)
        image.configure(image=state["photo"])
        ref = refs[index]
        lines = ["channel                       prediction      reference          error"]
        for i, channel in enumerate(CHANNELS):
            p = f"{prediction[i]: .4f}" if valid else "--"
            q = f"{ref[2][i]: .4f}" if ref is not None and ref[3] else "--"
            err = f"{prediction[i]-ref[2][i]: .4f}" if valid and ref is not None and ref[3] else "--"
            lines.append(f"{channel:28} {p:>12} {q:>14} {err:>14}")
        details.configure(text="\n".join(lines))
        status.configure(text=f"Frame {frame_id} | timestamp {time:.6f} s | {'valid' if valid else 'warm-up/invalid'}")
        if int(slider.get()) != index:
            slider.set(index)
        draw_plot()

    def tick():
        state["timer"] = None
        if not state["playing"]: return
        index = state["index"]
        if index >= len(records)-1:
            state["playing"] = False
            return
        delay = max(1, round(1000 * (records[index+1][1] - records[index][1])))
        def advance():
            if state["playing"]:
                show(state["index"]+1)
                tick()
        state["timer"] = window.after(delay, advance)

    def toggle():
        state["playing"] = not state["playing"]
        if state["playing"]:
            tick()
        elif state["timer"] is not None:
            window.after_cancel(state["timer"])
            state["timer"] = None

    ttk.Button(controls, text="Previous", command=lambda: show(state["index"]-1)).pack(side="left")
    ttk.Button(controls, text="Play / pause", command=toggle).pack(side="left")
    ttk.Button(controls, text="Next", command=lambda: show(state["index"]+1)).pack(side="left")
    slider.configure(command=lambda value: show(int(float(value))) if int(float(value)) != state["index"] else None)
    selected.trace_add("write", lambda *_: draw_plot())
    def close():
        video_reader.close()
        window.destroy()
    window.protocol("WM_DELETE_WINDOW", close)
    show(0)
    window.mainloop()
