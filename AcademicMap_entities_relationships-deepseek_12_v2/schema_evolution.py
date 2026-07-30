from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from methods_relationship_code_2.kg_constraints.autoschema import (
    evolve_schema_observations,
)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _resolve_from(base: Path, value: str, fallback: str) -> Path:
    candidate = Path(value or fallback).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate offline schema candidates from a DeepSeek 9 sidecar request."
    )
    parser.add_argument("--request", required=True)
    parser.add_argument("--mode", choices=("off", "local", "llm"))
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--output")
    args = parser.parse_args()

    request_path = Path(args.request).expanduser().resolve()
    request = _read_json(request_path)
    base = request_path.parent
    observations_path = _resolve_from(
        base,
        str(request.get("observations_path") or ""),
        "schema_observations.json",
    )
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else _resolve_from(
            base,
            str(request.get("output_path") or ""),
            "schema_candidates.json",
        )
    )
    mode = args.mode or str(request.get("mode") or "local")
    observations = _read_json(observations_path)
    if mode == "off":
        result = {
            "mode": "off",
            "candidates": [],
            "candidate_count": 0,
            "qualified_count": 0,
            "llm_calls": 0,
            "llm_failures": 0,
            "ontology_modified": False,
            "approval_file_required": True,
        }
    else:
        result = evolve_schema_observations(
            observations,
            mode=mode,
            llm_settings={
                "model": args.model or os.getenv("ACADEMICMAP_MODEL", ""),
                "base_url": args.base_url or os.getenv("ACADEMICMAP_BASE_URL", ""),
                "api_key": (
                    os.getenv("ACADEMICMAP_API_KEY")
                    or os.getenv("DEEPSEEK_API_KEY")
                    or os.getenv("OPENAI_API_KEY")
                    or ""
                ),
                "request_timeout": int(os.getenv("ACADEMICMAP_REQUEST_TIMEOUT", "300")),
                "max_retries": int(os.getenv("ACADEMICMAP_MAX_RETRIES", "3")),
            },
        )
    _atomic_json(output_path, result)
    print(
        f"Schema candidates written to {output_path} "
        f"({result.get('qualified_count', 0)} qualified)"
    )


if __name__ == "__main__":
    main()
