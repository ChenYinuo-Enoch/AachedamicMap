from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "methods_relationship_code_2"))

import builtins
from unittest.mock import patch

import pytest

from methods_relationship_code_2.kg_constraints.community import (
    LeidenUnavailable,
    preflight_community_dependencies,
)


def test_full_profile_fails_fast_without_leiden_dependencies() -> None:
    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name in {"igraph", "leidenalg"}:
            raise ImportError(f"blocked {name}")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=blocked_import):
        with pytest.raises(LeidenUnavailable) as captured:
            preflight_community_dependencies(
                pipeline_profile="full", global_fallback_enabled=False
            )
    assert str(captured.value) == (
        "Full profile requires python-igraph and leidenalg. "
        "Install the community dependency group or explicitly enable global fallback."
    )


def test_explicit_global_fallback_allows_missing_leiden_dependencies() -> None:
    preflight_community_dependencies(
        pipeline_profile="full", global_fallback_enabled=True
    )
