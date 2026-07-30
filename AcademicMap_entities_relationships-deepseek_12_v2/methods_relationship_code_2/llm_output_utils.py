"""Compatibility import for request-level metrics helpers."""

import sys
from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from methods_relationship_code_2.shared import request_metrics as _implementation

sys.modules[__name__] = _implementation

