"""Package-level compatibility name for synonym decision APIs."""

import sys

from . import decisions as _implementation


sys.modules[__name__] = _implementation

