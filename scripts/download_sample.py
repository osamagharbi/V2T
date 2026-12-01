"""Download the pinned official comma2k19 example, checking every Git blob hash."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen

COMMIT = "4c7f1a6e1957745beadc1def0e7225f559b09a2a"
ROUTE = "b0c9d2329ad1606b|2018-08-02--08-34-47"
SAFE_ROUTE = "b0c9d2329ad1606b_2018-08-02--08-34-47"
PREFIX = f"Example_1/{ROUTE}/40/"
API = f"https://api.github.com/repos/commaai/comma2k19/git/trees/{COMMIT}?recursive=1"
RAW = f"https://raw.githubusercontent.com/commaai/comma2k19/{COMMIT}/"


def get(url):
    with urlopen(Request(url, headers={"User-Agent": "V2T-sample-acquisition"}), timeout=60) as response:
        return response.read()


def sample_entries(tree):
    if tree.get("truncated"):
        raise ValueError("GitHub returned an incomplete tree")
    entries = [item for item in tree["tree"] if item["type"] == "blob" and item["path"].startswith(PREFIX)]
    if not entries or not any(item["path"] == PREFIX + "video.hevc" for item in entries):
        raise ValueError("Expected sample video not found in tree")
    for item in entries:
        parts = PurePosixPath(item["path"][len(PREFIX):]).parts
        if not parts or any(part in (".", "..") or ":" in part or "\\" in part for part in parts):
            raise ValueError("Unsafe sample path")
    return entries


def verify_blob(data, entry):
    digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if len(data) != entry["size"] or digest != entry["sha"]:
        raise ValueError(f"Size or Git blob hash mismatch: {entry['path']}")


def acquire(destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / SAFE_ROUTE / "40"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing sample: {target}")
    entries = sample_entries(json.loads(get(API)))
    total = sum(item["size"] for item in entries)
    free = shutil.disk_usage(destination).free
    if free < total * 2:
        raise OSError(f"Insufficient free disk space: need at least {total * 2} bytes; have {free}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v2t-sample-", dir=target.parent) as temp:
        root = Path(temp) / "40"
        root.mkdir()
        for item in entries:
            relative = PurePosixPath(item["path"][len(PREFIX):])
            path = root.joinpath(*relative.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            data = get(RAW + quote(item["path"], safe="/"))
            verify_blob(data, item)
            path.write_bytes(data)
            print(f"Verified {relative} ({len(data)} bytes)", flush=True)
        manifest = {"source": "https://github.com/commaai/comma2k19", "commit_sha": COMMIT,
                    "original_route_id": ROUTE, "local_route_id": SAFE_ROUTE, "segment_id": "40",
                    "files": [{"path": i["path"][len(PREFIX):], "size": i["size"], "git_blob_sha1": i["sha"]} for i in entries]}
        (root / "v2t-source.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(root, target)
    print(f"Sample ready: {target}; {len(entries)} files, {total} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", default="data/raw", help="local raw-data directory")
    args = parser.parse_args()
    try:
        acquire(args.destination)
    except (OSError, ValueError) as error:
        print(f"Sample acquisition failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
