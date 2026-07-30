"""Compatibility loader for the archived v0 extraction script."""

from pathlib import Path


_MODULE_NAME = __name__
_ARCHIVED = (
    Path(__file__).resolve().parent.parent
    / "archive"
    / "methods_relationship_legacy"
    / "extract_relationships_v0.py"
)
__name__ = "methods_relationship_legacy.extract_relationships_v0"
exec(compile(_ARCHIVED.read_bytes(), str(_ARCHIVED), "exec"), globals(), globals())
__name__ = _MODULE_NAME

if _MODULE_NAME == "__main__":
    main()

