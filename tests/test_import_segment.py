import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

spec = importlib.util.spec_from_file_location("import_segment", Path(__file__).resolve().parents[1] / "scripts" / "import_segment.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
ROUTE = "abc123|2018-08-02--08-34-47"
PREFIX = "Chunk_1/" + ROUTE + "/40/"


class ImportTests(unittest.TestCase):
    def make_archive(self, root, entries):
        path = root / "chunk.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in entries:
                archive.writestr(name, data)
        return path

    def test_import_identity_content_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = self.make_archive(root, [(PREFIX + "video.hevc", b"video"), (PREFIX + "global_pose/frame_times", b"times"), (PREFIX.replace("/40/", "/41/") + "video.hevc", b"other")])
            target = module.import_segment(archive, ROUTE, "40", root / "raw")
            self.assertEqual((target / "video.hevc").read_bytes(), b"video")
            self.assertEqual((target / "global_pose/frame_times").read_bytes(), b"times")
            self.assertEqual(json.loads((target / "v2t-source.json").read_text(encoding="utf-8"))["original_route_id"], ROUTE)
            with self.assertRaises(FileExistsError):
                module.import_segment(archive, ROUTE, "40", root / "raw")

    def test_rejects_traversal_collisions_and_invalid_names(self):
        for extra in ["../escape", PREFIX + "../escape", PREFIX + "VIDEO.HEVC", PREFIX + "CON.txt"]:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                archive = self.make_archive(root, [(PREFIX + "video.hevc", b"video"), (extra, b"bad")])
                with self.assertRaises(ValueError):
                    module.import_segment(archive, ROUTE, "40", root / "raw")
                self.assertFalse((root / "raw" / module.route_directory(ROUTE) / "40").exists())

    def test_identifiers_and_missing_segment(self):
        with self.assertRaises(ValueError):
            module.route_directory("../evil|route")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = self.make_archive(root, [(PREFIX + "video.hevc", b"x")])
            with self.assertRaises(ValueError):
                module.import_segment(archive, ROUTE, "41", root / "raw")


if __name__ == "__main__":
    unittest.main()
