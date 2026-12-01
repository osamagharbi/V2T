"""Import one route segment from an official comma2k19 chunk ZIP.

Example: python scripts/import_segment.py Chunk_1.zip 'dongle|start' 40 data/raw
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tempfile
import zipfile


def route_directory(route):
    # A reversible identity is stored in the manifest, not inferred from this name.
    if not re.fullmatch(r"[A-Za-z0-9]+\|[A-Za-z0-9_-]+", route):
        raise ValueError("Invalid route ID; expected dongle|start_time")
    return "route-" + hashlib.sha256(route.encode("utf-8")).hexdigest()


def import_segment(archive, route, segment, destination):
    safe_route = route_directory(route)
    if not re.fullmatch(r"[0-9]+", segment):
        raise ValueError("Segment ID must contain only digits")
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    parent = destination / safe_route
    target = parent / segment
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {target}")
    with zipfile.ZipFile(archive) as source:
        selected = []
        names = set()
        for info in source.infolist():
            name = info.filename
            # Reject dangerous names globally, including Windows path syntax.
            raw_parts = name.split("/")
            if (name.startswith("/") or "\\" in name or any(p in (".", "..") or ":" in p for p in raw_parts)):
                raise ValueError(f"Unsafe archive path: {name}")
            parts = PurePosixPath(name).parts
            matches = [i for i in range(len(parts) - 1) if parts[i] == route and parts[i + 1] == segment]
            if not matches or info.is_dir():
                continue
            if len(matches) != 1:
                raise ValueError(f"Ambiguous route path: {name}")
            tail = parts[matches[0] + 2:]
            if not tail or any(not p or p.endswith((".", " ")) or re.search(r'[<>:"|?*\x00-\x1f]', p) or re.fullmatch(r'(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?', p) for p in tail):
                raise ValueError(f"Non-portable path: {name}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Symlink in archive: {name}")
            key = "/".join(tail).casefold()
            if key in names or key == "v2t-source.json":
                raise ValueError(f"Colliding archive path: {name}")
            names.add(key)
            selected.append((info, tail))
        if not selected or "video.hevc" not in names:
            raise ValueError("Requested segment and video.hevc not found")
        total = sum(info.file_size for info, _ in selected)
        if shutil.disk_usage(destination).free < total * 2:
            raise OSError("Insufficient space to safely import selected segment")
        parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="v2t-import-", dir=parent) as temp:
            root = Path(temp) / segment
            root.mkdir()
            for info, tail in selected:
                output = root.joinpath(*tail)
                output.parent.mkdir(parents=True, exist_ok=True)
                with source.open(info) as src, output.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
            manifest = {"source_archive": Path(archive).name, "original_route_id": route,
                        "local_route_id": safe_route, "segment_id": segment,
                        "files": [{"path": "/".join(tail), "size": info.file_size,
                                   "zip_crc32": f"{info.CRC:08x}"} for info, tail in selected]}
            (root / "v2t-source.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            os.rename(root, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("route")
    parser.add_argument("segment")
    parser.add_argument("destination", nargs="?", default="data/raw")
    args = parser.parse_args()
    try:
        print(import_segment(args.archive, args.route, args.segment, args.destination))
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"Import failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
