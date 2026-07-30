from __future__ import annotations

import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any


_HYPHEN_TRANSLATION = str.maketrans(
    {character: "-" for character in "‐‑‒–—−﹘﹣－"}
)


def normalized_text(value: str) -> str:
    return surface_key(value)


def surface_key(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).translate(
        _HYPHEN_TRANSLATION
    )
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*([/:])\s*", r"\1", text)
    text = re.sub(r"[\s_-]+", " ", text)
    return text.casefold()


def atomic_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path: str | Path, fallback: Any) -> Any:
    source = Path(path)
    if not source.is_file():
        return fallback
    return json.loads(source.read_text(encoding="utf-8"))
