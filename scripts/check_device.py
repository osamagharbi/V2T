"""Report PyTorch device availability and execute a small numerical smoke test."""

import os
from pathlib import Path
import sys

# Optional local workaround for a machine with an outdated system VC runtime.
# Normal installations do not require this directory.
runtime_handle = None
runtime = Path(sys.prefix) / "msvc-runtime"
if os.name == "nt" and runtime.is_dir():
    runtime_handle = os.add_dll_directory(str(runtime))

import torch
import torchvision

print(f"PyTorch {torch.__version__}; Torchvision {torchvision.__version__}")
print(f"PyTorch CUDA runtime: {torch.version.cuda}; CUDA available: {torch.cuda.is_available()}")
for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
    a = torch.arange(16, device=device, dtype=torch.float32).reshape(4, 4)
    result = (a @ a).sum().item()
    if result != 3920.0:
        raise RuntimeError(f"Unexpected {device} computation result: {result}")
    print(f"{device}: matrix multiplication passed, sum={result}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
