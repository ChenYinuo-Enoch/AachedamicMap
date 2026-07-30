"""Compatibility import for pipeline performance metrics."""

import sys

from academicmap_pipeline import metrics as _implementation


sys.modules[__name__] = _implementation

