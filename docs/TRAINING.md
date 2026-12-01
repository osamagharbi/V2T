# Training and video-only prediction (under development)

## Selecting a model and input adapter

The framework currently provides `flow_gru` (the default) and `flow_mean`, which consume cached RAFT flow, and `rgb_mean`, a small direct RGB model that needs no RAFT checkpoint. These are framework fixtures and baselines; their accuracy is not established. Select a model at training time; the checkpoint records its ID and constructor configuration, and evaluation and prediction restore that model and input adapter automatically.

```text
python scripts/train.py manifest.json RUN_DIR --model flow_mean --device auto
```

A trusted Python module can register an additional PyTorch model factory. Its `forward` must accept a flow tensor of shape `(batch, time, 2, height, width)` and return `(batch, 7)` normalized outputs. For example, put the following in a module reachable on `PYTHONPATH`:

```python
from torch import nn
from video2telemetry.model_registry import register_model

class MyFlowModel(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 7))

    def forward(self, flow):
        return self.net(flow.mean(dim=(1, 3, 4)))

register_model("my_flow_model", MyFlowModel)
```

Pass `--plugin my_module --model my_flow_model --model-config model.json` to training, where the JSON object supplies constructor arguments, and pass `--plugin my_module` again to evaluation and prediction. For an RGB model, register it with `register_model("my_rgb_model", MyModel, input_kind="rgb")`; its input is `(batch, time, 3, height, width)` floating-point RGB in `[0,1]`. Both model types output `(batch, 7)` normalized predictions. A plugin can compose multiple PyTorch stages within its model. A plugin executes Python code: load only modules you trust. Checkpoints do not automatically import modules. New checkpoints record the explicitly loaded plugin module and its file hash, which are checked during resume, evaluation and prediction. The module is not packaged and its imported dependencies are not hashed. Inputs other than RGB or flow and custom preprocessing outside the model still need an adapter.

## Direct RGB workflow

For each segment, cache decoded frames without any pretrained model. The RGB model receives frame windows; timestamps determine ordering, gap resets and output alignment, but are not passed as an input tensor. Models needing elapsed-time values as features require an additional adapter.

```text
python scripts/cache_rgb.py VIDEO RGB_CACHE_DIR --frame-count N --timestamps FRAME_TIMES.npy
```

Omit `--timestamps` only for video with reliable presentation timestamps. RGB caching and inference use the same aspect-preserving resize, centered zero padding and uint8 rounding, followed by division by 255. Preprocessing runs on CPU for consistency, while the model can run on CUDA. Add `"rgb_cache": "relative/path/to/cache"` to every segment entry in the manifest, with the matching `video_sha256` from that cache's metadata. Keep the existing labels, convention declaration and route split. Then:

```text
python scripts/train.py manifest.json RUN_DIR --model rgb_mean --device auto
python scripts/predict.py VIDEO RUN_DIR/best.pt predictions.csv --device auto --camera-assumptions "describe camera mounting" --timestamps FRAME_TIMES.npy
python scripts/evaluate.py manifest.json RUN_DIR/best.pt report.json --stationary-force FX FY FZ --device auto
```

RGB model comparison reports the model, training-mean and stationary baselines; the flow-regression baseline is omitted because this adapter has no flow inputs. Labels still require independent physical verification before real training. Synthetic tests validate mechanics, not vehicle-telemetry accuracy.

These commands provide a training path; they do not establish that the sample's sensor conventions or RAFT weight terms have been verified. The provisional output of `scripts/align_sample.py` is **not** verified vehicle-frame specific force and must not be relabeled as such. Obtain and check the checkpoint's provenance and terms separately. The user will run real dataset training once the project is ready; synthetic tests are debugging evidence only.

Each recording needs a flow cache and independently prepared frame-aligned labels. Use original complete route IDs, with separate routes for training, validation and test. All paths in the manifest are relative to the manifest. Do not select or tune models with test routes. Hashing large caches on startup can take time but preserves their identities in the checkpoint.

Create each cache with an appropriately licensed local RAFT-Small state dictionary. `--frame-count` is the actual decoded count. Raw HEVC requires an explicit one-dimensional NumPy `.npy` timestamp array in seconds; ordinary video can use actual container PTS. Check the timestamps and checkpoint hash independently:

```text
python scripts/cache_flow.py VIDEO RAFT_WEIGHTS CACHE_DIR --frame-count N --timestamps FRAME_TIMES.npy --expected-sha256 CHECKPOINT_SHA256 --device auto
```

Omit `--timestamps` only for video with reliable presentation timestamps. The command records the video hash in `CACHE_DIR/metadata.json`. The preparation command below can create a NumPy `.npz` containing `frame_ids` (N integers), `timestamps` (N seconds), `values` (N x 7), and `valid` (N booleans). Times and frame IDs must match the cache. `values` uses this exact order: speed in m/s; x/y/z specific force in m/s²; x/y/z angular velocity in rad/s. Label preparation, clock synchronization, frame transformations, calibration and units require independent verification; the command cannot verify these from a declaration. Invalid labels are excluded from windows.

After independently establishing the measurement convention and calibration, create a JSON configuration in this shape and replace the illustrative values with the verified values. Offsets are **added** to sensor timestamps to put them on the frame clock; scales convert sensor values to the stated SI units and may include a sign correction. The rotation maps the scaled sensor vectors into the target frame. The filter is centered and uses future reference measurements offline; it is never used for inference. `verified_by_operator` must remain false until the calibration, units and timing are actually verified.

```json
{
  "verified_by_operator": false,
  "coordinate_convention": "describe the verified vehicle frame",
  "acceleration_convention": "describe specific force, gravity and calibration",
  "timing": "describe verified sensor/video clock alignment and filtering",
  "sensor_to_vehicle_rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  "unit_scales": {"speed": 1, "accelerometer": 1, "gyro": 1},
  "clock_offsets_s": {"speed": 0, "accelerometer": 0, "gyro": 0},
  "filter": {"cutoff_hz": 5, "output_rate_hz": 20, "max_gap_s": 0.1, "taps": 101}
}
```

```text
python scripts/prepare_labels.py SEGMENT VERIFIED_CONFIG.json labels.npz
```

The associated `labels.json` records source and video hashes, the supplied calibration, validity count and filter policy. When present, training verifies it against the labels, cache, route and manifest conventions. The sample's calibration and convention are not established by this command.

Example manifest structure (replace all placeholders with actual data):

```json
{
  "split": {"train": ["route-a"], "validation": ["route-b"], "test": ["route-c"], "seed": 0},
  "label_conventions": {
    "verified_by_operator": true,
    "coordinate_convention": "describe the verified vehicle frame",
    "acceleration_convention": "describe specific force, gravity and calibration",
    "timing": "describe verified sensor/video clock alignment and filtering",
    "channels": ["speed_mps", "specific_force_x_mps2", "specific_force_y_mps2", "specific_force_z_mps2", "angular_velocity_x_radps", "angular_velocity_y_radps", "angular_velocity_z_radps"]
  },
  "segments": [
    {"route_id": "route-a", "segment_id": "0", "flow_cache": "a/cache", "labels": "a/labels.npz", "video_sha256": "VIDEO_A_HASH"},
    {"route_id": "route-b", "segment_id": "0", "flow_cache": "b/cache", "labels": "b/labels.npz", "video_sha256": "VIDEO_B_HASH"},
    {"route_id": "route-c", "segment_id": "0", "flow_cache": "c/cache", "labels": "c/labels.npz", "video_sha256": "VIDEO_C_HASH"}
  ]
}
```

The operator assertion must only be made after verifying the actual labels. Every video hash must match its cache; route/segment identifiers must be unique; all split routes need usable windows. Windows do not cross segment boundaries, invalid labels, missing frame IDs, or invalid flow transitions. Target normalization is computed from training windows alone. All caches must share flow preprocessing, dimensions, weights, units and gap settings. SHA-256 identities for the inputs are retained in the checkpoint, including the test cache: test data are not used in training or validation.

```text
python scripts/train.py manifest.json RUN_DIR --device auto --batch-size 4 --epochs 10
python scripts/train.py manifest.json RUN_DIR --device auto --batch-size 4 --epochs 20 --resume
python scripts/predict.py VIDEO RUN_DIR/best.pt RAFT_WEIGHTS predictions.csv --device auto --camera-assumptions "describe camera mounting" --timestamps FRAME_TIMES.npy
python scripts/evaluate.py manifest.json RUN_DIR/best.pt report.json --stationary-force FX FY FZ --device auto
```

Use the same options for resume, except for increasing the total epoch count. `auto` selects CUDA when available, then MPS, then CPU; explicit `cpu`, `cuda` and `cuda:0` are supported when installed. Prediction reads video, timestamps, model and RAFT weights only; it checks the RAFT hash and preprocessing against the training checkpoint. The CSV includes invalid warm-up frames and a metadata sidecar. Prediction on a new recording requires timing appropriate to that recording, not its reference telemetry. Linux, the real pretrained model, actual vehicle-label workflow, independent evaluation and performance remain unvalidated.

For timed image sequences pass a directory as `VIDEO`, add `--images`, and provide one timestamp per image with `--timestamps`. Images are ordered lexically by filename; use zero-padded names where needed. The comparison command fits mean and ridge baselines on training windows and reports them, the supplied stationary-force baseline and the neural model on the same held-out windows. Choose the stationary force and ridge setting before examining test results. Its report includes pointwise metrics; lag and spectral analysis are omitted because concatenated windows need not be continuous or equally spaced.

## Export and local viewer

Choose a `.csv` or `.parquet` prediction output name. Parquet requires `pyarrow` from `requirements-optional.txt`; its invalid predictions are null and its JSON sidecar records the same provenance as CSV. Use the local viewer to inspect a recording:

```text
python scripts/view.py VIDEO predictions.csv
python scripts/view.py VIDEO predictions.parquet --reference aligned_reference.csv
```

The optional reference must use the same seven channel names, frame IDs, timestamps and `valid_prediction` field as the prediction export; matching IDs with different timestamps are rejected. The viewer shows the current frame, channel values, instantaneous differences, selected-channel MAE/RMSE, synchronized plots, playback, stepping and scrubbing. Missing or invalid references are excluded from metrics. Backward seeking re-decodes from the start to keep memory bounded, so seeking through long recordings may be slow. The viewer is not a scientific validation of model accuracy or alignment.
