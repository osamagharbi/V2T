"""Audit raw Cap'n Proto Android accelerometer events against processed data.

Requires optional pycapnp and a compatible openpilot log.capnp schema, including
its imports. The schema must be selected independently and its source recorded.
"""

import argparse
import bz2
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.raw_sensor_audit import compare_accelerometers
from video2telemetry.segment import load_signal


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", type=Path)
    parser.add_argument("schema", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--schema-source", required=True, help="Exact source URL and revision for the selected schema")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Output exists")
    try:
        import capnp
    except ImportError as exc:
        raise ImportError("Raw log auditing requires optional pycapnp") from exc
    schema = capnp.load(str(args.schema.resolve()))
    log = args.segment / "raw_log.bz2"
    data = bz2.decompress(log.read_bytes())
    times, values = [], []
    events, skipped_unknown = 0, 0
    for event in schema.Event.read_multiple_bytes(data):
        events += 1
        try:
            kind = event.which()
        except Exception:
            skipped_unknown += 1
            continue
        if kind != "sensorEvents":
            continue
        for sensor in event.sensorEvents:
            try:
                if sensor.which() == "acceleration" and sensor.source == "android" and sensor.type == 1:
                    times.append(sensor.timestamp * 1e-9)
                    values.append(list(sensor.acceleration.v))
            except Exception as exc:
                raise ValueError("Could not decode a sensor event with the supplied schema") from exc
    processed = load_signal(args.segment, "IMU", "accelerometer")
    report = compare_accelerometers(times, values, processed.timestamps, processed.values)
    report.update({"schema_source": args.schema_source, "schema_sha256": sha256(args.schema),
                   "raw_log_sha256": sha256(log), "events": events, "unknown_event_types": skipped_unknown,
                   "sensor_source": "android", "sensor_type": 1})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
