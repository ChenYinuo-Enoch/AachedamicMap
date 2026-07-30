from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ResolutionConfig:
    name_top_k: int = 8
    profile_top_k: int = 8
    name_min_similarity: float = 0.60
    profile_min_similarity: float = 0.60
    profile_max_contexts: int = 3
    profile_context_max_chars: int = 240
    profile_max_neighbors: int = 5
    embedding_batch_size: int = 128
    algorithm_version: str = "multiview-name-context-v1"
    schema_version: str = "academicmap-six-types-v1"
    approved_decisions_file: str = "approved_entity_decisions.yaml"

    def validate(self) -> "ResolutionConfig":
        if self.name_top_k < 1 or self.profile_top_k < 1:
            raise ValueError("name_top_k and profile_top_k must be positive")
        for name in ("name_min_similarity", "profile_min_similarity"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.profile_max_contexts < 1 or self.profile_context_max_chars < 32:
            raise ValueError("profile context limits are invalid")
        if self.profile_max_neighbors < 0 or self.embedding_batch_size < 1:
            raise ValueError("profile neighbor or embedding batch limit is invalid")
        if not self.algorithm_version.strip() or not self.schema_version.strip():
            raise ValueError("algorithm_version and schema_version are required")
        return self


def load_config(path: str | Path | None = None) -> ResolutionConfig:
    source = Path(path).expanduser().resolve() if path else Path(__file__).with_name(
        "resolution_config.yaml"
    )
    payload: dict[str, Any] = {}
    if source.is_file():
        loaded = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Synonym resolution config must be a mapping: {source}")
        payload = loaded
    allowed = {item.name for item in fields(ResolutionConfig)}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unknown synonym resolution settings: {unknown}")
    return ResolutionConfig(**payload).validate()


def config_path(path: str | Path | None = None) -> Path:
    return (
        Path(path).expanduser().resolve()
        if path
        else Path(__file__).with_name("resolution_config.yaml")
    )
