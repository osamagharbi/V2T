import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.segment import decode_frames, load_frame_times, load_signal


class SegmentTests(unittest.TestCase):
    def test_explicitly_corrupt_frame_is_rejected(self):
        class CorruptFrame:
            is_corrupt = True

        class Container:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def decode(self, **kwargs):
                yield CorruptFrame()

        with patch("video2telemetry.segment.av.open", return_value=Container()):
            with self.assertRaisesRegex(ValueError, "Corrupt video frame 0"):
                list(decode_frames("fixture.hevc", [0.]))

    def test_video_order_rgb_and_count_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.mp4"
            with av.open(str(path), "w") as container:
                stream = container.add_stream("mpeg4", rate=10)
                stream.width = stream.height = 32
                stream.pix_fmt = "yuv420p"
                for level in (20, 100, 220):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), level, dtype=np.uint8), format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            frames = list(decode_frames(path, [1.0, 1.1, 1.3]))
            self.assertEqual([x[0] for x in frames], [0, 1, 2])
            self.assertEqual([x[1] for x in frames], [1.0, 1.1, 1.3])
            self.assertEqual(frames[0][2].shape, (32, 32, 3))
            self.assertLess(frames[0][2].mean(), frames[1][2].mean())
            self.assertLess(frames[1][2].mean(), frames[2][2].mean())
            for times in ([1.0, 1.1], [1.0, 1.1, 1.2, 1.3], [1.0, 1.0, 1.2]):
                with self.assertRaises(ValueError):
                    list(decode_frames(path, times))
            truncated = Path(temp) / "truncated.mp4"
            data = path.read_bytes()
            truncated.write_bytes(data[:len(data) // 2])
            with self.assertRaises((ValueError, av.FFmpegError)):
                list(decode_frames(truncated, [1.0, 1.1, 1.3]))

    def test_raw_signals_and_timestamp_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            signal = root / "processed_log" / "IMU" / "accelerometer"
            signal.mkdir(parents=True)
            with (signal / "t").open("wb") as f:
                np.save(f, np.array([3., 4.]))
            values = np.array([[1., 2., 3.], [4., 5., 6.]])
            with (signal / "value").open("wb") as f:
                np.save(f, values)
            np.testing.assert_array_equal(load_signal(root, "IMU", "accelerometer").values, values)
            (root / "global_pose").mkdir()
            with (root / "global_pose" / "frame_times").open("wb") as f:
                np.save(f, [1., 1.])
            with self.assertRaises(ValueError):
                load_frame_times(root)


if __name__ == "__main__":
    unittest.main()
