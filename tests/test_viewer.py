from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.export import export_csv
from video2telemetry.viewer import align_reference, load_records, VideoReader, launch


class ViewerTests(unittest.TestCase):
    def test_reference_matching_and_missing_data(self):
        meta = {k: "fixture" for k in ("model_version", "checkpoint_id", "coordinate_convention", "acceleration_convention", "camera_assumptions", "timing")}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prediction, reference = root / "p.csv", root / "r.csv"
            export_csv(prediction, [1., 1.1, 1.2], np.ones((3, 7)), [False, True, True], meta, frame_ids=[0, 1, 2])
            export_csv(reference, [1.1, 1.2], np.ones((2, 7)), [True, True], meta, frame_ids=[1, 2])
            p, r = load_records(prediction), load_records(reference)
            matched = align_reference(p, r)
            self.assertIsNone(matched[0])
            self.assertEqual(matched[1][0], 1)
            self.assertFalse(p[0][3])
            bad = list(r)
            bad[0] = (1, 2., bad[0][2], True)
            with self.assertRaises(ValueError):
                align_reference(p, bad)

    def test_frame_seek_and_end_of_video(self):
        with tempfile.TemporaryDirectory() as temp:
            video = Path(temp) / "video.mp4"
            with av.open(str(video), "w") as container:
                stream = container.add_stream("mpeg4", rate=10)
                stream.width = stream.height = 32
                stream.pix_fmt = "yuv420p"
                for v in (10, 100, 220):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), v, np.uint8), format="rgb24")
                    for packet in stream.encode(frame): container.mux(packet)
                for packet in stream.encode(): container.mux(packet)
            reader = VideoReader(video)
            try:
                later = np.asarray(reader.get(2)).mean()
                earlier = np.asarray(reader.get(0)).mean()
                self.assertGreater(later, earlier)
                with self.assertRaises(ValueError):
                    reader.get(3)
            finally:
                reader.close()

    def test_viewer_controls_with_synthetic_video(self):
        try:
            import tkinter as tk
            from tkinter import ttk
        except ImportError:
            self.skipTest("Tk not installed")
        try:
            original_tk = tk.Tk
            probe = original_tk()
            probe.withdraw()
            probe.destroy()
        except tk.TclError:
            self.skipTest("Tk desktop not available")
        meta = {k: "fixture" for k in ("model_version", "checkpoint_id", "coordinate_convention", "acceleration_convention", "camera_assumptions", "timing")}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video, prediction, reference = root / "video.mp4", root / "p.csv", root / "r.csv"
            export_csv(prediction, [0., .1, .2], np.ones((3, 7)), [False, True, True], meta)
            export_csv(reference, [0., .1, .2], np.ones((3, 7)) * 2, [True, True, True], meta)
            with av.open(str(video), "w") as container:
                stream = container.add_stream("mpeg4", rate=10)
                stream.width = stream.height = 32
                stream.pix_fmt = "yuv420p"
                for v in (10, 100, 220):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), v, np.uint8), format="rgb24")
                    for packet in stream.encode(frame): container.mux(packet)
                for packet in stream.encode(): container.mux(packet)
            observed = []
            def create_window():
                window = original_tk()
                window.withdraw()
                real_mainloop = window.mainloop
                def exercise():
                    controls = next(w for w in window.winfo_children() if isinstance(w, ttk.Frame))
                    buttons = [w for w in controls.winfo_children() if isinstance(w, ttk.Button)]
                    slider = next(w for w in window.winfo_children() if isinstance(w, tk.Scale))
                    labels = [w for w in window.winfo_children() if isinstance(w, ttk.Label)]
                    observed.append("2 paired samples" in labels[3].cget("text"))
                    buttons[2].invoke()
                    observed.append(slider.get())
                    buttons[0].invoke()
                    observed.append(slider.get())
                    slider.set(2)
                    window.update()
                    observed.append(slider.get())
                    buttons[0].invoke()
                    buttons[1].invoke()
                    window.after(250, window.quit)
                    real_mainloop()
                    observed.append(slider.get())
                    window.tk.call(window.protocol("WM_DELETE_WINDOW"))
                window.mainloop = exercise
                return window
            with patch("tkinter.Tk", side_effect=create_window):
                launch(video, prediction, reference)
            self.assertEqual(observed, [True, 1, 0, 2, 2])
