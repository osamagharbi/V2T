import csv
import json
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.evaluation import metrics
from video2telemetry.export import export_csv, export_parquet, CHANNELS


class EvaluationExportTests(unittest.TestCase):
    def test_parquet_validity_metadata_and_roundtrip(self):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("optional pyarrow is not installed")
        meta = {key: "test" for key in ("model_version", "checkpoint_id", "coordinate_convention", "acceleration_convention", "camera_assumptions", "timing")}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out.parquet"
            export_parquet(path, [1., 1.1], np.ones((2, 7)), [False, True], meta, frame_ids=[3, 5])
            table = pq.read_table(path)
            self.assertEqual(table.column_names, ["frame_id", "timestamp_s", *CHANNELS, "valid_prediction"])
            self.assertEqual(table["frame_id"].to_pylist(), [3, 5])
            self.assertEqual(table["speed_mps"].to_pylist(), [None, 1.])
            self.assertEqual(table["valid_prediction"].to_pylist(), [False, True])
            self.assertEqual(json.loads(path.with_suffix(".parquet.json").read_text())["schema_version"], 1)
            with self.assertRaises(FileExistsError):
                export_parquet(path, [1., 1.1], np.ones((2, 7)), [False, True], meta)
    def test_metrics_and_delay(self):
        rng = np.random.default_rng(42)
        reference = rng.normal(size=300)
        prediction = np.r_[np.zeros(3), reference[:-3]]
        result = metrics(reference, prediction, sample_rate_hz=20)
        self.assertAlmostEqual(result["lag_seconds"], .15)
        perfect = metrics(reference, reference, sample_rate_hz=20)
        self.assertEqual(perfect["mae"], 0)
        self.assertEqual(perfect["rmse"], 0)
        self.assertIsNone(metrics(np.ones(5), np.ones(5), sample_rate_hz=20)["correlation"])

    def test_csv_validity_metadata_and_overwrite(self):
        meta = {key: "test" for key in ("model_version", "checkpoint_id", "coordinate_convention", "acceleration_convention", "camera_assumptions", "timing")}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out.csv"
            export_csv(path, [1., 1.1], np.ones((2, 7)), [False, True], meta, frame_ids=[3, 5])
            with path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["speed_mps"], "")
            self.assertEqual(rows[1]["speed_mps"], "1.0")
            self.assertEqual([row["frame_id"] for row in rows], ["3", "5"])
            self.assertEqual(json.loads(path.with_suffix('.csv.json').read_text(encoding='utf-8'))['schema_version'], 1)
            with self.assertRaises(FileExistsError):
                export_csv(path, [1., 1.1], np.ones((2, 7)), [False, True], meta)
            with self.assertRaises(ValueError):
                export_csv(Path(temp) / "bad.csv", [1., 1.], np.ones((2, 7)), [True, True], meta)


if __name__ == "__main__":
    unittest.main()
