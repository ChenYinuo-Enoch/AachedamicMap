"""Compatibility loader for the archived extraction consistency script."""

from pathlib import Path


_MODULE_NAME = __name__
_ARCHIVED = (
    Path(__file__).resolve().parent.parent
    / "archive"
    / "methods_relationship_legacy"
    / "consistency_test.py"
)
__name__ = "methods_relationship_legacy.consistency_test"
exec(compile(_ARCHIVED.read_bytes(), str(_ARCHIVED), "exec"), globals(), globals())
__name__ = _MODULE_NAME

if _MODULE_NAME == "__main__":
    main()

