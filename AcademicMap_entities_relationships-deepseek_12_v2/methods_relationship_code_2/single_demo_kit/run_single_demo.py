"""Compatibility entry point for the relocated single-paper demo."""

import runpy
from pathlib import Path


_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "single_demo_kit"
    / "run_single_demo.py"
)
runpy.run_path(str(_SCRIPT), run_name="__main__")

