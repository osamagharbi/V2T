# Video2Telemetry

V2T provides modular flow and RGB telemetry models, route-isolated training, video-only prediction, evaluation, CSV/Parquet export and a local viewer. It remains under development: no real-data trained telemetry model or independent accuracy evaluation exists yet. The [plan](docs/PLAN.md), [task checklist](docs/TODO.md) and [validation record](docs/VALIDATION.md) describe the current state.

## Data tools

Create an isolated Python environment and install the pinned data dependencies:

```text
python -m venv .venv
python -m pip install -r requirements-data.txt
python -m pip install -r requirements-optional.txt
```

Activate the virtual environment before the second command, or call its Python executable directly (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on Linux). Windows/Python 3.14.2 has been exercised; other combinations are not yet verified.

```text
python scripts/download_sample.py
python scripts/inspect_segment.py data/raw/b0c9d2329ad1606b_2018-08-02--08-34-47/40
python scripts/align_sample.py data/raw/b0c9d2329ad1606b_2018-08-02--08-34-47/40 data/processed/sample-aligned.csv
python scripts/run_tests.py
```

The downloader verifies files against a pinned upstream Git commit and refuses to overwrite an existing sample. The alignment output is **provisional reference data**, not validated vehicle-frame telemetry: clock offsets, accelerometer convention and mounting remain under investigation. Its centered low-pass filter uses future sensor measurements only for offline labels. Raw data is retained. The model tests require a functioning PyTorch installation; test results and environment constraints are recorded in [VALIDATION.md](docs/VALIDATION.md).

For existing official chunk ZIPs, `python scripts/import_segment.py CHUNK.zip 'dongle|start_time' SEGMENT data/raw` extracts one selected segment, preserving its original route ID in metadata. The importer has passed fixtures but has not yet been tested on an official chunk ZIP. Do not download large chunks or run expensive training without the user's approval.

## Device support

The framework supports CPU execution and optional CUDA or other available PyTorch backends. Install matching PyTorch and Torchvision builds separately using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/); a CUDA-capable driver alone does not establish that the installed PyTorch build can use it. Windows installations also need compatible Microsoft C++ runtime libraries. Linux is a supported target but has not been tested in this environment; graphical viewing additionally requires a system Python build with Tk support (often `python3-tk`). Device support, combinations and actual benchmark results must be verified before claims are made.

Run `python scripts/check_device.py` to check the installed PyTorch build and execute small CPU and, when available, CUDA operations. On this development machine only, a Microsoft runtime was extracted into the virtual environment's `msvc-runtime` directory; the device and test scripts add that optional directory to the DLL search path. A normal installation can instead use the current official Microsoft Visual C++ Redistributable. This workaround is not required on all systems.

On the current Windows environment, the tested CUDA combination is Python 3.14.2, PyTorch 2.15.0+cu132 and Torchvision 0.29.2+cu132. Install the matching pair from the official CUDA 13.2 wheel index only when your driver supports it:

```text
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
```

For CPU-only execution, select the CPU index instead. CUDA availability and tiny synthetic tests have passed on the local RTX A2000; no real-data throughput or accuracy has been measured.
# Training workflow

The cache, route-isolated training, model plugins, prediction, evaluation and viewer commands are documented in [docs/TRAINING.md](docs/TRAINING.md). The project is not yet validated end to end on real telemetry; check the stated label and pretrained-weight gates before use.

