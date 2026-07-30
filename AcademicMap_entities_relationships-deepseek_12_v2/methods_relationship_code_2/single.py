"""Compatibility entry point for the reorganized extraction package."""

import sys
from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from methods_relationship_code_2.extraction import runner as _implementation


if __name__ == "__main__":
    _implementation.run_extraction()
else:
    sys.modules[__name__] = _implementation

