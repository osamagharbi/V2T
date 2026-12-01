"""Run project tests, using a local Windows VC runtime when present."""

import os
from pathlib import Path
import sys
import unittest

runtime_handle = None
runtime = Path(sys.prefix) / "msvc-runtime"
if os.name == "nt" and runtime.is_dir():
    runtime_handle = os.add_dll_directory(str(runtime))

root = Path(__file__).resolve().parents[1]
suite = unittest.defaultTestLoader.discover(str(root / "tests"))
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(not result.wasSuccessful())
