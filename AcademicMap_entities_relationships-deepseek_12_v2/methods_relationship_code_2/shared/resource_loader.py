"""Canonical resource loaders shared by every V2 extraction entry point."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_RESOURCE_DIR = Path(__file__).resolve().parents[1] / "resources"
_SINGLE_EXTRACTION_PROMPT = _RESOURCE_DIR / "single_extraction_prompt.txt"


def single_extraction_prompt_path() -> Path:
    """Return the only official extraction prompt path."""
    if not _SINGLE_EXTRACTION_PROMPT.is_file():
        raise FileNotFoundError(
            f"Missing canonical extraction prompt: {_SINGLE_EXTRACTION_PROMPT}"
        )
    return _SINGLE_EXTRACTION_PROMPT


@lru_cache(maxsize=1)
def load_single_extraction_prompt() -> str:
    """Load the canonical UTF-8 prompt without depending on the current directory."""
    return single_extraction_prompt_path().read_text(encoding="utf-8")
