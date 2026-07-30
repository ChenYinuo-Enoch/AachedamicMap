from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_bundle(bundle_path: str | Path) -> dict[str, Any]:
    path = Path(bundle_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Result bundle not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Bundle must be a JSON object: {path}")
    return payload
