from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "methods_relationship_code_2"))

from methods_relationship_code_2.entity_resolution.cache import DecisionCache
from methods_relationship_code_2.entity_resolution.candidates import (
    CandidateCluster,
    discover_topk_candidates,
)
from methods_relationship_code_2.entity_resolution.canonicalization import canonicalize_profiles
from methods_relationship_code_2.entity_resolution.precision_first import (
    evaluate_precision_gold,
    head_term_compatible,
    second_pass_contradiction,
)
from methods_relationship_code_2.entity_resolution.profiles import EntityProfile
from methods_relationship_code_2.kg_constraints.config import load_constraint_config


def profile(key: str, name: str) -> EntityProfile:
    return EntityProfile(key=key, name=name, entity_type="Method")


def candidate(left: str, right: str, *, name_score: float | None = 0.99) -> CandidateCluster:
    return CandidateCluster(
        cluster_id=f"pair:{left}:{right}",
        entity_type="Method",
        member_keys=(left, right),
        mean_similarity=0.95,
        source="name_topk+profile_topk",
        requires_manual_review=False,
        name_similarity=name_score,
        profile_similarity=0.91,
        name_route="topk" if name_score is not None else "",
    )


def canonicalize(tmp_path: Path, profiles, clusters, provider, **kwargs):
    return canonicalize_profiles(
        profiles,
        clusters,
        existing_canonical_names=set(),
        cache_path=tmp_path / "decisions.sqlite3",
        cache_mode="off",
        model="offline-test",
        schema_version="v2",
        algorithm_version="academicmap-v2-precision-first",
        rules_sha256="rules-v2",
        base_url="",
        api_key="",
        request_timeout=1,
        max_retries=1,
        retry_base_delay=0,
        retry_max_delay=0,
        pair_concurrency_min=1,
        pair_concurrency_max=1,
        decision_provider=provider,
        approved_decisions={},
        **kwargs,
    )


def test_precision_first_config_is_the_default() -> None:
    config = load_constraint_config()
    assert config.candidate_top_k == 8
    assert config.candidate_similarity_min == 0.60
    assert config.mutual_top_k_required is True
    assert config.auto_apply_llm_only_same is False
    assert config.profile_only_can_produce_same is False
    assert config.name_channel_required_for_same is True
    assert config.same_name_similarity_min == 0.90
    assert config.same_profile_similarity_min == 0.75
    assert config.max_same_component_size == 5
    assert config.global_fallback_enabled is False
    assert config.incremental_global_fallback == "disabled"


def test_mutual_top_k_removes_one_way_candidates() -> None:
    profiles = [profile("a", "Alpha Network"), profile("b", "Beta Network"), profile("c", "Gamma Network")]
    vectors = {"a": [1.0, 0.0], "b": [0.8, 0.6], "c": [0.7, 0.714142842]}
    clusters, report = discover_topk_candidates(
        profiles,
        profile_vectors={},
        name_vectors=vectors,
        name_top_k=1,
        profile_top_k=1,
        name_min_similarity=0.0,
        profile_min_similarity=0.0,
        mutual_top_k_required=True,
    )
    assert [item.member_keys for item in clusters] == [("b", "c")]
    assert report["one_way_candidate_count"] == 2
    assert report["mutual_candidate_count"] == 1
    assert report["mutual_candidate_reduction_rate"] == 0.5


def test_llm_only_same_is_review_only(tmp_path: Path) -> None:
    profiles = [profile("a", "Alpha Network"), profile("b", "Beta Network")]
    result = canonicalize(tmp_path, profiles, [candidate("a", "b")], lambda *_: "SAME")
    decision = result.decisions[0]
    assert decision["decision"] == "SAME"
    assert decision["decision_source"] == "llm"
    assert decision["applied"] is False
    assert decision["merge_conflict"] == "llm_same_requires_review"
    assert any(item["reason"] == "llm_same_requires_review" for item in result.review_queue)


def test_profile_only_same_cannot_auto_merge(tmp_path: Path) -> None:
    profiles = [profile("a", "Alpha Network"), profile("b", "Beta Network")]
    result = canonicalize(
        tmp_path,
        profiles,
        [candidate("a", "b", name_score=None)],
        lambda *_: "SAME",
        auto_apply_llm_only_same=True,
    )
    assert result.decisions[0]["applied"] is False
    assert result.decisions[0]["merge_conflict"] == "profile_only_same_forbidden"


def test_component_over_five_is_not_merged(tmp_path: Path) -> None:
    profiles = [profile(str(index), f"Method {index}") for index in range(6)]
    clusters = [candidate("0", str(index)) for index in range(1, 6)]
    trusted = {tuple(sorted(("0", str(index)))) for index in range(1, 6)}
    result = canonicalize(
        tmp_path,
        profiles,
        clusters,
        lambda *_: "AMBIGUOUS",
        trusted_registry_pairs=trusted,
        max_same_component_size=5,
    )
    assert not any(item["applied"] for item in result.decisions)
    assert any(item["reason"] == "same_component_size_exceeded" for item in result.review_queue)


def test_multiple_existing_ids_fail_closed(tmp_path: Path) -> None:
    profiles = [profile("a", "Alpha Network"), profile("b", "Beta Network")]
    result = canonicalize(
        tmp_path,
        profiles,
        [candidate("a", "b")],
        lambda *_: "AMBIGUOUS",
        trusted_registry_pairs={("a", "b")},
        existing_canonical_ids={"a": "entity:1", "b": "entity:2"},
    )
    assert result.decisions[0]["applied"] is False
    assert any(item["reason"] == "multiple_existing_canonical_ids" for item in result.review_queue)


def test_gold_precision_and_false_merge_gate() -> None:
    benchmark_path = ROOT / "benchmarks" / "entity_resolution_gold_v2.json"
    fixture_path = ROOT / "tests" / "fixtures" / "entity_resolution_gold_v2.json"
    assert fixture_path.read_bytes() == benchmark_path.read_bytes()
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    metrics = evaluate_precision_gold(payload["pairs"])
    assert metrics.pair_count >= 60
    assert metrics.precision >= 0.98
    assert metrics.false_merge_count == 0
    assert metrics.same_recall >= 0.90
    assert metrics.confusion_matrix["false_positive"] == 0
    assert set(metrics.category_confusion) == {
        "acronym", "format_plural", "hierarchy", "same_domain", "version", "difficult_negative",
        "known_wrong_merge"
    }


def test_head_term_and_second_pass_contradiction() -> None:
    assert head_term_compatible("Graph Neural Networks", "Graph Neural Network")
    assert not head_term_compatible("Graph Neural Network", "Graph Convolutional Layer")
    assert second_pass_contradiction("BERT v1", "BERT v2") == "version_or_dimension_conflict"


def test_decision_cache_key_is_symmetric_and_semantically_invalidated() -> None:
    base = dict(
        model="model",
        entity_type="Method",
        left_name="A",
        right_name="B",
        left_context_sha256="ctx-a",
        right_context_sha256="ctx-b",
        schema_version="schema-v2",
        prompt_sha256="prompt-v2",
        rules_sha256="rules-v2",
        algorithm_version="algo-v2",
    )
    key = DecisionCache.key(**base)
    swapped = DecisionCache.key(**{**base, "left_name": "B", "right_name": "A", "left_context_sha256": "ctx-b", "right_context_sha256": "ctx-a"})
    assert key == swapped
    for field in ("schema_version", "prompt_sha256", "rules_sha256", "algorithm_version", "left_context_sha256"):
        changed = {**base, field: base[field] + "-changed"}
        assert DecisionCache.key(**changed) != key
