import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("download_sample", Path(__file__).resolve().parents[1] / "scripts" / "download_sample.py")
sample = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sample)


def entry(name, data):
    return {"type": "blob", "path": sample.PREFIX + name, "size": len(data),
            "sha": hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()}


class AcquisitionTests(unittest.TestCase):
    def test_acquires_verified_data_and_preserves_route(self):
        data = b"example video"
        tree = json.dumps({"truncated": False, "tree": [entry("video.hevc", data)]}).encode()
        with tempfile.TemporaryDirectory() as temp, patch.object(sample, "get", side_effect=[tree, data]):
            sample.acquire(temp)
            root = Path(temp) / sample.SAFE_ROUTE / "40"
            self.assertEqual((root / "video.hevc").read_bytes(), data)
            self.assertEqual(json.loads((root / "v2t-source.json").read_text(encoding="utf-8"))["original_route_id"], sample.ROUTE)
            with self.assertRaises(FileExistsError):
                sample.acquire(temp)

    def test_corruption_does_not_publish_sample(self):
        tree = json.dumps({"truncated": False, "tree": [entry("video.hevc", b"correct")]}).encode()
        with tempfile.TemporaryDirectory() as temp, patch.object(sample, "get", side_effect=[tree, b"corrupt"]):
            with self.assertRaises(ValueError):
                sample.acquire(temp)
            self.assertFalse((Path(temp) / sample.SAFE_ROUTE / "40").exists())

    def test_rejects_truncated_tree_and_traversal(self):
        with self.assertRaises(ValueError):
            sample.sample_entries({"truncated": True, "tree": []})
        with self.assertRaises(ValueError):
            sample.sample_entries({"tree": [entry("video.hevc", b"a"), entry("../escape", b"b")]})


if __name__ == "__main__":
    unittest.main()
