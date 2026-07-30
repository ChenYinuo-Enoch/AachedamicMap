from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(METHODS))

from entity_resolution.canonicalization import CanonicalizationResult
from kg_constraints.config import load_constraint_config
from kg_constraints.pipeline import _quality_gates


def _canonical(decisions=None, mapping=None) -> CanonicalizationResult:
    return CanonicalizationResult(
        canonical_by_profile=mapping or {}, groups={}, alias_map={}, decisions=decisions or [],
        ambiguous_clusters=[], cache_hits=0, llm_failures=0,
    )


def _config():
    loaded = load_constraint_config(ROOT / "methods_relationship_code_2" / "kg_constraints" / "configs" / "precision_first_v2.yaml")
    return replace(loaded, pipeline_profile="baseline")


def test_candidate_quality_gates_pass_clean_offline_fixture() -> None:
    bundle = {"papers": [], "entities": [], "relationships": [], "graph": {"nodes": [], "edges": []}}
    gates = _quality_gates(
        bundle, set(), canonicalization=_canonical(), candidate_discovery={},
        community_routing={}, config=_config(),
    )
    assert gates["passed"] is True
    assert gates["gold_pair_count"] == 64
    assert gates["gold_same_precision"] >= 0.98
    assert gates["gold_false_merge_count"] == 0
    assert gates["secret_scan_failure_count"] == 0


def test_candidate_quality_gates_block_applied_llm_only_same() -> None:
    decision = {
        "decision": "SAME", "decision_source": "llm",
        "left_profile_key": "a", "right_profile_key": "b",
    }
    gates = _quality_gates(
        {"papers": [], "entities": [], "relationships": [], "graph": {"nodes": [], "edges": []}},
        set(), canonicalization=_canonical([decision], {"a": "a", "b": "a"}),
        candidate_discovery={}, community_routing={}, config=_config(),
    )
    assert gates["passed"] is False
    assert gates["llm_only_same_applied_count"] == 1
    assert "llm_only_same_applied_count" in gates["blocked_reasons"]
