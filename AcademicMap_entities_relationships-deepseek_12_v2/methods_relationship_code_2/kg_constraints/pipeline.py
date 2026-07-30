from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

from entity_resolution.candidates import (
    CandidateCluster,
    discover_incremental_topk_candidates,
    discover_topk_candidates,
)
from entity_resolution.community_routing import build_community_routes
from entity_resolution.embeddings import (
    EmbeddingProvider,
    load_name_embeddings,
    load_profile_embeddings,
)
from entity_resolution.entity_rules import load_approved_entity_decisions
from entity_resolution.profiles import build_entity_profiles, profile_manifest
from entity_resolution.precision_first import evaluate_precision_gold
from tools.secret_scan import scan as scan_secrets

from .autoschema import SchemaSuggestionProvider, collect_schema_observations
from .bundle import build_constraint_bundle
from .candidates import (
    augment_with_name_embedding_candidates,
    discover_candidate_clusters,
)
from .canonicalization import (
    CanonicalizationResult,
    DecisionProvider,
    canonicalize_profiles,
)
from .community import (
    CommunityResult,
    detect_final_communities,
    preflight_community_dependencies,
)
from .config import ConstraintConfig
from .relation_normalization import (
    RelationNormalizationResult,
    RelationReviewProvider,
    review_ambiguous_relations,
)
from .registry import CanonicalRegistry
from .schema import load_schema_catalog
from .structure_audit import build_structure_audit
from .validation import (
    ValidationResult,
    filter_progress_by_paper_ids,
    merge_progress_payloads,
    merge_raw_run_progress,
    surface_key,
    validate_run_progress,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _timed_call(
    timing_provider: Callable[..., Any] | None,
    stage: str,
    operation: Callable[[], Any],
    *,
    metadata: dict[str, Any] | None = None,
) -> Any:
    context = (
        timing_provider(stage, metadata=metadata or {})
        if timing_provider is not None
        else nullcontext()
    )
    with context:
        return operation()


@dataclass(frozen=True)
class ConstraintResult:
    mode: str
    candidate_cross_bundle_path: Path
    report_path: Path | None
    schema_candidates_path: Path | None
    registry_path: Path | None
    report: dict[str, Any]
    review_queue_path: Path | None = None
    structure_audit_path: Path | None = None
    schema_observations_path: Path | None = None
    schema_sidecar_request_path: Path | None = None
    raw_progress_path: Path | None = None


def _read_json(path: Path, fallback: Any) -> Any:
    if not path.is_file():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _metrics_snapshot() -> dict[str, int]:
    try:
        module = __import__("llm_output_utils", fromlist=["metrics_snapshot"])
        return dict(module.metrics_snapshot())
    except (ImportError, AttributeError):
        return {}


def _counter_delta(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {
        key: max(0, int(after.get(key) or 0) - int(before.get(key) or 0))
        for key in set(after) | set(before)
    }


def _audit_paper_ids(item: Any) -> set[str]:
    if not isinstance(item, dict):
        return set()
    values = item.get("paper_ids") or (
        [item.get("paper_id")] if item.get("paper_id") else []
    )
    return {str(value).strip() for value in values if str(value or "").strip()}


def _merge_incremental_audit(
    previous: list[Any], current: list[Any], new_paper_ids: set[str]
) -> list[Any]:
    retained = [
        copy.deepcopy(item)
        for item in previous or []
        if not (_audit_paper_ids(item) & new_paper_ids)
    ]
    seen = {
        json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
        for item in retained
    }
    for item in current or []:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
        if key not in seen:
            retained.append(copy.deepcopy(item))
            seen.add(key)
    return retained


def _file_sha256(path_value: str | Path | None) -> str:
    if not path_value:
        return ""
    path = Path(path_value).expanduser()
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def _constraint_state_fingerprint(
    config: ConstraintConfig,
    *,
    schema_version: str,
    llm_settings: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "schema_version": schema_version,
        "algorithm_version": config.algorithm_version,
        "incremental_routing_version": config.incremental_routing_version,
        "pipeline_profile": config.pipeline_profile,
        "entity_resolution_mode": config.entity_resolution_mode,
        "model": str(llm_settings.get("model") or ""),
        "embedding_model": str(
            llm_settings.get("embedding_model") or config.embedding_model
        ),
        "candidate_strategy": config.candidate_strategy,
        "name_top_k": config.name_top_k,
        "profile_top_k": config.profile_top_k,
        "name_min_similarity": config.name_min_similarity,
        "profile_min_similarity": config.profile_min_similarity,
        "name_embedding_enabled": config.name_embedding_enabled,
        "name_embedding_algorithm_version": config.name_embedding_algorithm_version,
        "relation_candidate_limit": config.relation_candidate_limit,
        "files": {
            "approved_schema": _file_sha256(config.approved_schema_path),
            "relation_aliases": _file_sha256(config.relation_aliases_path),
            "approved_entity_decisions": _file_sha256(
                config.approved_entity_decisions_path
            ),
            "entity_rules": _file_sha256(
                PROJECT_ROOT
                / "methods_relationship_code_2"
                / "entity_resolution"
                / "entity_rules.py"
            ),
            "entity_prompt": _file_sha256(
                PROJECT_ROOT
                / "methods_relationship_code_2"
                / "entity_resolution"
                / "canonicalization.py"
            ),
            "relation_prompt": _file_sha256(
                PROJECT_ROOT
                / "methods_relationship_code_2"
                / "kg_constraints"
                / "relation_normalization.py"
            ),
            "relationship_validation": _file_sha256(
                PROJECT_ROOT
                / "methods_relationship_code_2"
                / "kg_constraints"
                / "validation.py"
            ),
            "candidate_retrieval": _file_sha256(
                PROJECT_ROOT
                / "methods_relationship_code_2"
                / "entity_resolution"
                / "candidates.py"
            ),
            "community_routing": _file_sha256(
                PROJECT_ROOT
                / "methods_relationship_code_2"
                / "entity_resolution"
                / "community_routing.py"
            ),
        },
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "components": payload}


def _merge_candidate_clusters(*groups: list[CandidateCluster]) -> list[CandidateCluster]:
    merged: dict[tuple[str, str], CandidateCluster] = {}
    for clusters in groups:
        for cluster in clusters:
            pair = tuple(sorted(cluster.member_keys))
            current = merged.get(pair)
            if current is None:
                merged[pair] = cluster
                continue
            sources = sorted(set(current.source.split("+")) | set(cluster.source.split("+")))
            name_scores = [
                score for score in (current.name_similarity, cluster.name_similarity)
                if score is not None
            ]
            profile_scores = [
                score for score in (current.profile_similarity, cluster.profile_similarity)
                if score is not None
            ]
            merged[pair] = replace(
                current,
                source="+".join(sources),
                name_similarity=max(name_scores) if name_scores else None,
                profile_similarity=max(profile_scores) if profile_scores else None,
                mean_similarity=max(current.mean_similarity, cluster.mean_similarity),
            )
    return [merged[pair] for pair in sorted(merged)]


def _existing_profile_representatives(
    profiles: list[Any], identity_info: dict[str, dict[str, str]]
) -> tuple[dict[str, str], dict[str, str]]:
    profiles_by_key = {profile.key: profile for profile in profiles}
    by_id: dict[str, list[str]] = {}
    names_by_id: dict[str, str] = {}
    for key, info in identity_info.items():
        canonical_id = str(info.get("canonical_id") or "")
        if not canonical_id or key not in profiles_by_key:
            continue
        by_id.setdefault(canonical_id, []).append(key)
        names_by_id[canonical_id] = str(info.get("canonical_name") or "")
    representatives: dict[str, str] = {}
    for canonical_id, keys in by_id.items():
        expected = surface_key(names_by_id.get(canonical_id, ""))
        representatives[canonical_id] = min(
            keys,
            key=lambda key: (
                surface_key(profiles_by_key[key].name) != expected,
                profiles_by_key[key].name.casefold(),
                key,
            ),
        )
    return representatives, names_by_id


def _query_has_unique_existing_same(
    query_key: str,
    result: CanonicalizationResult,
    existing_ids: dict[str, str],
) -> bool:
    matching = [
        item
        for item in result.decisions
        if query_key in {
            str(item.get("left_profile_key") or ""),
            str(item.get("right_profile_key") or ""),
        }
    ]
    if any(item.get("decision") == "AMBIGUOUS" for item in matching):
        return False
    target_ids: set[str] = set()
    applied_same = False
    same_without_existing_id = False
    for item in matching:
        if item.get("decision") != "SAME" or not item.get("applied"):
            continue
        applied_same = True
        other = (
            str(item.get("right_profile_key") or "")
            if str(item.get("left_profile_key") or "") == query_key
            else str(item.get("left_profile_key") or "")
        )
        if existing_ids.get(other):
            target_ids.add(existing_ids[other])
        else:
            same_without_existing_id = True
    conflicts = any(
        query_key in set(item.get("member_keys") or [])
        or query_key == str(item.get("member_profile_key") or "")
        for item in result.review_queue
    )
    return (
        applied_same
        and len(target_ids) == 1
        and not same_without_existing_id
        and not conflicts
    )


def _describe_communities(
    result: CommunityResult,
    entities: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> CommunityResult:
    records_by_id = {
        str(record.get("paper_id") or ""): record
        for record in records
        if str(record.get("paper_id") or "").strip()
    }
    entities_by_id = {
        str(entity.get("id") or ""): entity
        for entity in entities
        if str(entity.get("id") or "").strip()
    }
    described: list[dict[str, Any]] = []
    for community in result.communities:
        members = [
            entities_by_id[member_id]
            for member_id in community.get("members") or []
            if member_id in entities_by_id
        ]
        theme_counts: dict[str, int] = {}
        for entity in members:
            for paper_id in entity.get("paper_ids") or []:
                theme = str(
                    (records_by_id.get(str(paper_id)) or {}).get("top_theme") or ""
                ).strip()
                if theme:
                    theme_counts[theme] = theme_counts.get(theme, 0) + 1
        representatives = sorted(
            members,
            key=lambda entity: (
                -int(entity.get("relation_count") or 0),
                -int(entity.get("mention_count") or 0),
                str(entity.get("name") or "").casefold(),
            ),
        )[:5]
        described.append(
            {
                **community,
                "top_theme_distribution": dict(
                    sorted(theme_counts.items(), key=lambda item: (-item[1], item[0]))
                ),
                "representative_entities": [
                    {
                        "id": str(entity.get("id") or ""),
                        "name": str(entity.get("name") or ""),
                        "type": str(entity.get("type") or ""),
                    }
                    for entity in representatives
                ],
            }
        )
    return CommunityResult(
        membership=dict(result.membership),
        communities=described,
        dependency_error=result.dependency_error,
    )


def _baseline_summary(bundle: dict[str, Any]) -> dict[str, int]:
    quality = bundle.get("quality_report") or {}
    return {
        "papers": len(bundle.get("papers") or []),
        "entities": len(bundle.get("entities") or []),
        "relationships": len(bundle.get("relationships") or bundle.get("relations") or []),
        "rejected_relationships": len(bundle.get("rejected_relationships") or []),
        "orphan_entities": int(quality.get("orphan_entity_count") or 0),
    }


TRUSTED_REGISTRY_SOURCES = {
    "canonical",
    "human_approval",
    "surface_equivalence",
    "explicit_textual_abbreviation",
    "same_paper_regular_plural",
    "trusted_registry_identity",
}


def _add_forced_pair(
    forced: dict[tuple[str, str], str],
    left: str,
    right: str,
    source: str,
) -> None:
    pair = tuple(sorted((left, right)))
    if pair[0] == pair[1]:
        return
    previous = set(filter(None, str(forced.get(pair) or "").split("+")))
    previous.add(source)
    forced[pair] = "+".join(sorted(previous))


def _baseline_resolution_context(
    profiles: list[Any], baseline: dict[str, Any]
) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    by_surface: dict[str, list[Any]] = {}
    for profile in profiles:
        by_surface.setdefault(surface_key(profile.name), []).append(profile)
    forced: dict[tuple[str, str], str] = {}
    for alias, canonical in (baseline.get("synonym_map") or {}).items():
        for left in by_surface.get(surface_key(str(alias)), []):
            for right in by_surface.get(surface_key(str(canonical)), []):
                if left.entity_type == right.entity_type:
                    _add_forced_pair(
                        forced,
                        left.key,
                        right.key,
                        "baseline_synonym_recheck",
                    )

    baseline_ids = {
        (
            surface_key(str(entity.get("name") or "")),
            str(entity.get("type") or entity.get("core_type") or ""),
        ): str(entity.get("id") or "")
        for entity in baseline.get("entities") or []
        if str(entity.get("name") or "").strip() and str(entity.get("id") or "").strip()
    }
    preferred = {
        profile.key: baseline_ids[(surface_key(profile.name), profile.entity_type)]
        for profile in profiles
        if (surface_key(profile.name), profile.entity_type) in baseline_ids
    }
    return forced, preferred


def _registry_resolution_context(
    profiles: list[Any], identity_info: dict[str, dict[str, str]]
) -> tuple[
    dict[tuple[str, str], str],
    set[tuple[str, str]],
    dict[str, str],
]:
    profiles_by_key = {profile.key: profile for profile in profiles}
    by_id: dict[str, list[str]] = {}
    preferred: dict[str, str] = {}
    for profile_key, info in identity_info.items():
        canonical_id = str(info.get("canonical_id") or "")
        source = str(info.get("source") or "")
        if not canonical_id or profile_key not in profiles_by_key:
            continue
        by_id.setdefault(canonical_id, []).append(profile_key)
        if source in TRUSTED_REGISTRY_SOURCES:
            preferred[profile_key] = canonical_id

    forced: dict[tuple[str, str], str] = {}
    trusted: set[tuple[str, str]] = set()
    for keys in by_id.values():
        for left, right in combinations(sorted(set(keys)), 2):
            if profiles_by_key[left].entity_type != profiles_by_key[right].entity_type:
                continue
            _add_forced_pair(forced, left, right, "prior_registry_recheck")
            left_source = str(identity_info[left].get("source") or "")
            right_source = str(identity_info[right].get("source") or "")
            if (
                left_source in TRUSTED_REGISTRY_SOURCES
                and right_source in TRUSTED_REGISTRY_SOURCES
            ):
                trusted.add((left, right))
    return forced, trusted, preferred


def _synonym_differences(
    baseline: dict[str, Any], candidate_map: dict[str, str]
) -> dict[str, Any]:
    old = {
        str(key): str(value)
        for key, value in (baseline.get("synonym_map") or {}).items()
    }
    keys = sorted(set(old) | set(candidate_map), key=str.casefold)
    changed = [
        {
            "alias": key,
            "baseline": old.get(key),
            "constrained": candidate_map.get(key),
        }
        for key in keys
        if old.get(key) != candidate_map.get(key)
    ]
    return {
        "baseline_count": len(old),
        "constrained_count": len(candidate_map),
        "difference_count": len(changed),
        "differences": changed,
    }


def _quality_gates(
    bundle: dict[str, Any],
    valid_paper_ids: set[str],
    *,
    canonicalization: CanonicalizationResult | None = None,
    candidate_discovery: dict[str, Any] | None = None,
    community_routing: dict[str, Any] | None = None,
    config: ConstraintConfig | None = None,
) -> dict[str, Any]:
    papers = bundle.get("papers") or []
    entities = bundle.get("entities") or []
    relationships = bundle.get("relationships") or []
    paper_ids = [str(paper.get("paper_id") or "") for paper in papers]
    nonempty_paper_ids = [value for value in paper_ids if value]
    candidate_paper_ids = set(nonempty_paper_ids)
    entity_id_values = [str(entity.get("id") or "") for entity in entities]
    entity_ids = {value for value in entity_id_values if value}
    graph = bundle.get("graph") or {}
    graph_node_ids = {
        str(node.get("id") or "") for node in graph.get("nodes") or []
        if str(node.get("id") or "")
    }
    structural = {
        "missing_or_duplicate_paper_ids": sum(not value for value in paper_ids)
        + max(0, len(nonempty_paper_ids) - len(candidate_paper_ids)),
        "paper_set_mismatch": len(candidate_paper_ids ^ valid_paper_ids),
        "missing_stable_entity_ids": sum(not value for value in entity_id_values),
        "duplicate_stable_entity_ids": max(0, len([value for value in entity_id_values if value]) - len(entity_ids)),
        "missing_endpoint_ids": sum(not relation.get("source_id") or not relation.get("target_id") for relation in relationships),
        "unknown_endpoint_ids": sum(
            str(relation.get("source_id") or "") not in entity_ids
            or str(relation.get("target_id") or "") not in entity_ids
            for relation in relationships
        ),
        "self_loops": sum(relation.get("source_id") == relation.get("target_id") for relation in relationships),
        "relations_without_paper_id": sum(not relation.get("paper_ids") for relation in relationships),
        "relations_without_evidence_locations": sum(
            not relation.get("evidence_records")
            or any(not (record.get("evidence_locations") or record.get("evidence_span")) for record in relation.get("evidence_records") or [])
            for relation in relationships
        ),
        "unknown_entity_paper_ids": sum(
            len({str(value) for value in entity.get("paper_ids") or [] if str(value or "").strip()} - valid_paper_ids)
            for entity in entities
        ),
        "unknown_relationship_paper_ids": sum(
            len({str(value) for value in relation.get("paper_ids") or [] if str(value or "").strip()} - valid_paper_ids)
            for relation in relationships
        ),
        "incomplete_graph_references": sum(
            str(edge.get("from") or "") not in graph_node_ids or str(edge.get("to") or "") not in graph_node_ids
            for edge in graph.get("edges") or []
        ),
    }
    if canonicalization is None or config is None:
        return {**structural, "passed": not any(structural.values())}
    candidate_discovery = candidate_discovery or {}
    community_routing = community_routing or {}
    evidence_records = [record for relation in relationships for record in relation.get("evidence_records") or []]
    exact_records = [
        record for record in evidence_records
        if record.get("evidence_status") == "verified_exact"
        or bool((record.get("evidence_span") or {}).get("exact_match"))
    ]
    invalid_accepted_span_count = len(evidence_records) - len(exact_records)
    llm_only_same_applied_count = sum(
        1 for decision in canonicalization.decisions
        if decision.get("decision") == "SAME"
        and str(decision.get("decision_source") or decision.get("source") or "") in {"llm", "cache"}
        and canonicalization.canonical_by_profile.get(str(decision.get("left_profile_key") or ""))
        == canonicalization.canonical_by_profile.get(str(decision.get("right_profile_key") or ""))
    )
    oversized_same_component_count = sum(
        item.get("reason") == "same_component_too_large" for item in canonicalization.review_queue
    )
    canonical_id_conflict_count = sum(
        item.get("reason") == "multiple_existing_canonical_ids" for item in canonicalization.review_queue
    )
    gold_payload = _read_json(PROJECT_ROOT / "benchmarks" / "entity_resolution_gold_v2.json", {})
    gold = evaluate_precision_gold(list(gold_payload.get("pairs") or []))
    prompt_files = list((PROJECT_ROOT / "methods_relationship_code_2").rglob("single_extraction_prompt.txt"))
    prompt_single_source_failure_count = 0 if len(prompt_files) == 1 else 1
    prompt_hash = _file_sha256(prompt_files[0]) if len(prompt_files) == 1 else ""
    ontology_manifest = _read_json(PROJECT_ROOT / "ONTOLOGY_CHANGE_MANIFEST.json", {})
    expected_prompt_hash = str((ontology_manifest.get("current_sha256") or {}).get("extraction_prompt") or "")
    manifest_hash_mismatch_count = int(not prompt_hash or prompt_hash != expected_prompt_hash)
    secret_scan_failure_count = len(scan_secrets([PROJECT_ROOT]))
    missing_community_dependencies = [
        name for name in ("igraph", "leidenalg") if importlib.util.find_spec(name) is None
    ] if config.pipeline_profile == "full" and config.community_dependency_preflight else []
    global_fallback_count = int(community_routing.get("global_fallback_count") or 0)
    silent_global_fallback_count = global_fallback_count if not config.global_fallback_enabled else 0
    duplicate_request_prevented_count = max(
        0, int(candidate_discovery.get("raw_candidate_pair_count") or 0)
        - int(candidate_discovery.get("deduplicated_pair_count") or 0),
    )
    semantic = {
        "llm_only_same_applied_count": llm_only_same_applied_count,
        "oversized_same_component_count": oversized_same_component_count,
        "canonical_id_conflict_count": canonical_id_conflict_count,
        "gold_pair_count": gold.pair_count,
        "gold_same_precision": round(gold.precision, 6),
        "gold_same_recall": round(gold.same_recall, 6),
        "gold_false_merge_count": gold.false_merge_count,
        "invalid_accepted_span_count": invalid_accepted_span_count,
        "evidence_exact_match_rate": round(len(exact_records) / len(evidence_records), 6) if evidence_records else 1.0,
        "prompt_single_source_failure_count": prompt_single_source_failure_count,
        "manifest_hash_mismatch_count": manifest_hash_mismatch_count,
        "secret_scan_failure_count": secret_scan_failure_count,
        "missing_community_dependency_count": len(missing_community_dependencies),
        "missing_community_dependencies": missing_community_dependencies,
        "community_routed_count": int(community_routing.get("community_routed_count") or 0),
        "global_fallback_count": global_fallback_count,
        "silent_global_fallback_count": silent_global_fallback_count,
        "duplicate_request_prevented_count": duplicate_request_prevented_count,
    }
    blocked_reasons = [key for key, value in structural.items() if value]
    blocked_reasons.extend(
        key for key in (
            "llm_only_same_applied_count", "oversized_same_component_count",
            "canonical_id_conflict_count", "gold_false_merge_count",
            "invalid_accepted_span_count", "prompt_single_source_failure_count",
            "manifest_hash_mismatch_count", "secret_scan_failure_count",
            "missing_community_dependency_count", "silent_global_fallback_count",
        ) if semantic[key]
    )
    if gold.precision < 0.98:
        blocked_reasons.append("gold_same_precision_below_0_98")
    warnings = []
    if gold.same_recall < 0.80:
        warnings.append("gold_same_recall_below_0_80")
    return {
        **structural, **semantic,
        "gold_confusion_matrix": gold.confusion_matrix,
        "gold_category_confusion": gold.category_confusion,
        "warnings": warnings,
        "blocked_reasons": blocked_reasons,
        "passed": not blocked_reasons,
    }

def _sync_recovered_theme_relations(
    theme_outputs: dict[str, str], recovered: list[dict[str, Any]]
) -> None:
    by_theme: dict[str, list[dict[str, Any]]] = {}
    for item in recovered:
        by_theme.setdefault(str(item.get("theme") or ""), []).append(item)
    for theme, items in by_theme.items():
        path_value = theme_outputs.get(theme)
        if not path_value:
            continue
        path = Path(path_value)
        payload = _read_json(path, {})
        for item in items:
            relation = {key: value for key, value in item.items() if key != "theme"}
            payload.setdefault("all_structured_relationships", []).append(relation)
            statement = str(relation.get("statement") or "").strip()
            if not statement:
                statement = (
                    f"{relation.get('source', '')} "
                    f"{str(relation.get('relation') or '').replace('_', ' ')} "
                    f"{relation.get('target', '')}."
                )
            payload.setdefault("all_relationships", []).append(statement)
        payload["quarantined_relationships"] = [
            item
            for item in payload.get("quarantined_relationships") or []
            if not (
                item.get("theme") == theme
                and any(
                    recovered_item.get("paper_id") == item.get("paper_id")
                    and recovered_item.get("source") == item.get("source")
                    and recovered_item.get("target") == item.get("target")
                    and recovered_item.get("original_relation")
                    == item.get("original_relation")
                    for recovered_item in items
                )
            )
        ]
        _atomic_json(path, payload)


def run_constraint_pipeline(
    *,
    run_root: Path,
    structured_path: Path,
    baseline_cross_bundle_path: Path,
    output_dir: Path,
    config: ConstraintConfig,
    llm_settings: dict[str, Any],
    release_id: str = "",
    embedding_provider: EmbeddingProvider | None = None,
    name_embedding_provider: EmbeddingProvider | None = None,
    decision_provider: DecisionProvider | None = None,
    relation_review_provider: RelationReviewProvider | None = None,
    schema_suggestion_provider: SchemaSuggestionProvider | None = None,
    timing_provider: Callable[..., Any] | None = None,
    new_paper_ids: set[str] | None = None,
    affected_themes: set[str] | None = None,
) -> ConstraintResult:
    if config.community_dependency_preflight:
        preflight_community_dependencies(
            pipeline_profile=config.pipeline_profile,
            global_fallback_enabled=config.global_fallback_enabled,
        )
    if config.constraint_mode == "off":
        return ConstraintResult(
            mode="off",
            candidate_cross_bundle_path=baseline_cross_bundle_path,
            report_path=None,
            schema_candidates_path=None,
            registry_path=None,
            report={
                "mode": "off",
                "pipeline_profile": config.pipeline_profile,
                "executed": False,
            },
        )

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "constraint_report.json"
    schema_candidates_path = output_dir / "schema_candidates.json"
    schema_observations_path = output_dir / "schema_observations.json"
    schema_sidecar_request_path = output_dir / "schema_sidecar_request.json"
    review_queue_path = output_dir / "review_queue.json"
    structure_audit_path = output_dir / "structure_audit.json"
    candidate_cross_path = output_dir / "candidate_cross_bundle.json"
    registry_path = output_dir / "canonical_registry.sqlite3"
    constrained_progress_path = output_dir / "progress.constrained.json"
    raw_progress_path = output_dir / "raw_progress.json"
    delta_progress_path = output_dir / "incremental_delta_progress.json"
    retrieval_index_path = output_dir / "entity_retrieval_index.json"
    embedding_cache_path = Path(config.embedding_cache_path).expanduser().resolve() if config.embedding_cache_path else (
        PROJECT_ROOT / "runtime" / "constraint_embeddings.sqlite3"
    )
    decision_cache_path = Path(config.decision_cache_path).expanduser().resolve() if config.decision_cache_path else (
        PROJECT_ROOT / "runtime" / "constraint_decisions.sqlite3"
    )

    baseline = _read_json(baseline_cross_bundle_path, {})
    records = _read_json(structured_path, [])
    if not isinstance(records, list):
        raise ValueError(f"Structured records must be a JSON list: {structured_path}")
    previous_report = _read_json(report_path, {})
    previous_constrained = _read_json(constrained_progress_path, {})
    previous_retrieval_index = _read_json(retrieval_index_path, {})
    previous_candidate_available = candidate_cross_path.is_file()
    previous_registry_available = registry_path.is_file()
    before_metrics = _metrics_snapshot()
    schema = load_schema_catalog(config.approved_schema_path)
    state_fingerprint = _constraint_state_fingerprint(
        config, schema_version=schema.version, llm_settings=llm_settings
    )
    embedding_model = str(llm_settings.get("embedding_model") or config.embedding_model)
    embedding_base_url = str(llm_settings.get("embedding_base_url") or "")
    embedding_api_key = str(llm_settings.get("embedding_api_key") or "")
    embedding_timeout = int(
        llm_settings.get("request_timeout") or llm_settings.get("timeout") or 300
    )

    profile_features = config.feature_flags()
    relation_constraints_enabled = profile_features[
        "relationship_constraints_enabled"
    ]
    entity_resolution_enabled = profile_features["entity_resolution_enabled"]
    raw_progress = merge_raw_run_progress(run_root)
    _atomic_json(raw_progress_path, raw_progress)
    incremental_ids = {
        str(value).strip() for value in (new_paper_ids or set()) if str(value).strip()
    }
    incremental_enabled = bool(
        config.incremental_resolution_enabled and incremental_ids
    )
    incremental_fallback_reasons: list[str] = []
    if incremental_enabled:
        if not previous_constrained.get("all_keywords"):
            incremental_fallback_reasons.append("missing_base_constrained_progress")
        if not previous_candidate_available:
            incremental_fallback_reasons.append("missing_base_candidate_bundle")
        if not previous_registry_available:
            incremental_fallback_reasons.append("missing_base_registry")
        previous_fingerprint = previous_report.get("state_fingerprint") or {}
        if str(previous_fingerprint.get("sha256") or "") != state_fingerprint["sha256"]:
            incremental_fallback_reasons.append("constraint_state_fingerprint_changed")
    candidate_incremental = bool(
        incremental_enabled and not incremental_fallback_reasons
    )
    retrieval_index_rebuild_reason = ""
    retrieval_index_base = previous_retrieval_index
    if candidate_incremental:
        if not previous_retrieval_index.get("name") and not previous_retrieval_index.get(
            "profile"
        ):
            retrieval_index_rebuild_reason = "missing_retrieval_index"
            retrieval_index_base = {}
        elif str(previous_retrieval_index.get("state_fingerprint") or "") != str(
            state_fingerprint["sha256"]
        ):
            retrieval_index_rebuild_reason = "retrieval_index_fingerprint_changed"
            retrieval_index_base = {}
    delta_progress = (
        filter_progress_by_paper_ids(raw_progress, incremental_ids)
        if incremental_enabled
        else {}
    )
    if incremental_enabled:
        _atomic_json(delta_progress_path, delta_progress)
    elif delta_progress_path.exists():
        delta_progress_path.unlink()
    if relation_constraints_enabled:
        validation = _timed_call(
            timing_provider,
            "relationship_validation",
            lambda: validate_run_progress(
                run_root,
                records,
                schema,
                paper_ids=(incremental_ids if candidate_incremental else None),
            ),
            metadata={"profile": config.pipeline_profile},
        )
        relation_normalization = _timed_call(
            timing_provider,
            "relation_normalization",
            lambda: review_ambiguous_relations(
                validation.merged_progress,
                validation.quarantine,
                schema=schema,
                cache_path=decision_cache_path,
                candidate_limit=config.relation_candidate_limit,
                model=str(llm_settings.get("model") or ""),
                schema_version=schema.version,
                algorithm_version=config.algorithm_version,
                base_url=str(llm_settings.get("base_url") or ""),
                api_key=str(llm_settings.get("api_key") or ""),
                request_timeout=int(
                    llm_settings.get("request_timeout")
                    or llm_settings.get("timeout")
                    or 300
                ),
                max_retries=config.llm_max_retries,
                retry_base_delay=config.llm_retry_base_delay,
                retry_max_delay=config.llm_retry_max_delay,
                provider=relation_review_provider,
                aliases_path=config.relation_aliases_path,
                embedding_cache_path=embedding_cache_path,
                embedding_model=embedding_model,
                embedding_base_url=embedding_base_url,
                embedding_api_key=embedding_api_key,
                embedding_provider=embedding_provider,
            ),
            metadata={"profile": config.pipeline_profile},
        )
        if candidate_incremental:
            validation.merged_progress = merge_progress_payloads(
                previous_constrained, relation_normalization.progress
            )
            validation.quarantine = _merge_incremental_audit(
                list(previous_report.get("quarantine") or []),
                relation_normalization.quarantine,
                incremental_ids,
            )
            validation.warnings = _merge_incremental_audit(
                list(previous_report.get("soft_warnings") or []),
                validation.warnings,
                incremental_ids,
            )
            validation.raw_merged_progress = copy.deepcopy(raw_progress)
            validation.source_relation_count = len(
                raw_progress.get("all_structured_relationships") or []
            )
        else:
            validation.merged_progress = relation_normalization.progress
            validation.quarantine = relation_normalization.quarantine
        validation.accepted_relation_count = len(
            validation.merged_progress.get("all_structured_relationships") or []
        )
        _sync_recovered_theme_relations(
            validation.theme_outputs, relation_normalization.recovered
        )
    else:
        source_count = len(raw_progress.get("all_structured_relationships") or [])
        merged_without_constraints = (
            merge_progress_payloads(previous_constrained, delta_progress)
            if candidate_incremental
            else copy.deepcopy(raw_progress)
        )
        validation = ValidationResult(
            raw_merged_progress=copy.deepcopy(raw_progress),
            merged_progress=merged_without_constraints,
            quarantine=[],
            warnings=[],
            theme_outputs={},
            rule_counts={},
            source_relation_count=source_count,
            accepted_relation_count=source_count,
        )
        relation_normalization = RelationNormalizationResult(
            progress=validation.merged_progress,
            quarantine=[],
            recovered=[],
            decisions=[],
            cache_hits=0,
            failures=0,
            embedding_stats={},
        )
    _atomic_json(constrained_progress_path, validation.merged_progress)
    routing_delta_progress = (
        filter_progress_by_paper_ids(validation.merged_progress, incremental_ids)
        if candidate_incremental
        else delta_progress
    )

    profiles = _timed_call(
        timing_provider,
        "entity_profiles",
        lambda: build_entity_profiles(validation.merged_progress, records),
        metadata={"profile": config.pipeline_profile},
    )
    name_vectors: dict[str, list[float]] = {}
    name_embedding_error = ""
    name_embedding_stats: dict[str, Any] = {
        "profiles": len(profiles),
        "unique_names": 0,
        "cache_hits": 0,
        "runtime_reuses": 0,
        "embedded": 0,
        "batches": 0,
    }
    if entity_resolution_enabled and config.name_embedding_enabled:
        try:
            name_vectors, name_embedding_stats = _timed_call(
                timing_provider,
                "entity_name_embeddings",
                lambda: load_name_embeddings(
                    profiles,
                    cache_path=embedding_cache_path,
                    model=embedding_model,
                    algorithm_version=config.name_embedding_algorithm_version,
                    base_url=embedding_base_url,
                    api_key=embedding_api_key,
                    request_timeout=embedding_timeout,
                    max_retries=config.llm_max_retries,
                    retry_base_delay=config.llm_retry_base_delay,
                    retry_max_delay=config.llm_retry_max_delay,
                    provider=name_embedding_provider or embedding_provider,
                ),
            )
        except Exception as exc:
            if config.constraint_mode == "enforce":
                raise
            name_vectors = {}
            name_embedding_error = f"{type(exc).__name__}: {str(exc)[:500]}"

    profile_embedding_error = ""
    profile_vectors: dict[str, list[float]] = {}
    profile_embedding_stats: dict[str, Any] = {
        "profiles": len(profiles),
        "cache_hits": 0,
        "embedded": 0,
        "batches": 0,
        "skipped": not entity_resolution_enabled,
    }
    if entity_resolution_enabled:
        try:
            profile_vectors, profile_embedding_stats = _timed_call(
                timing_provider,
                "entity_profile_embeddings",
                lambda: load_profile_embeddings(
                    profiles,
                    cache_path=embedding_cache_path,
                    model=embedding_model,
                    base_url=embedding_base_url,
                    api_key=embedding_api_key,
                    request_timeout=embedding_timeout,
                    max_retries=config.llm_max_retries,
                    retry_base_delay=config.llm_retry_base_delay,
                    retry_max_delay=config.llm_retry_max_delay,
                    provider=embedding_provider,
                ),
            )
        except Exception as exc:
            if config.constraint_mode == "enforce":
                raise
            profile_vectors = {}
            profile_embedding_error = f"{type(exc).__name__}: {str(exc)[:500]}"
    baseline_forced, baseline_preferred_ids = _baseline_resolution_context(
        profiles, baseline
    )
    approved_decisions = load_approved_entity_decisions(
        config.approved_entity_decisions_path
    )
    profile_clusters: list[Any] = []
    cluster_report: dict[str, Any] = {
        "enabled": False,
        "diagnostic_only": True,
        "cluster_count": 0,
        "dependency_error": "",
    }
    community_routing_report: dict[str, Any] = {
        "enabled": False,
        "routes": [],
    }
    retrieval_index_to_write: dict[str, Any] = {}
    incremental_preliminary: CanonicalizationResult | None = None
    incremental_global_cluster_count = 0
    with CanonicalRegistry(registry_path) as registry:
        identity_info = registry.profile_identity_info(profiles)
        if entity_resolution_enabled:
            registry_forced, trusted_registry_pairs, registry_preferred_ids = (
                _registry_resolution_context(profiles, identity_info)
            )
        else:
            registry_forced = {}
            trusted_registry_pairs = set(baseline_forced)
            registry_preferred_ids = {}
        forced_pairs = dict(baseline_forced)
        if not candidate_incremental:
            for pair, source in registry_forced.items():
                for source_name in source.split("+"):
                    _add_forced_pair(forced_pairs, pair[0], pair[1], source_name)

        existing_names = registry.existing_canonical_names() | {
            (
                surface_key(str(entity.get("name") or "")),
                str(entity.get("type") or entity.get("core_type") or ""),
            )
            for entity in baseline.get("entities") or []
            if str(entity.get("name") or "").strip()
            and str(entity.get("type") or entity.get("core_type") or "").strip()
        }
        preferred_existing_ids = dict(baseline_preferred_ids)
        preferred_existing_ids.update(registry_preferred_ids)
        existing_profile_ids = {
            key: str(info.get("canonical_id") or "")
            for key, info in identity_info.items()
            if str(info.get("canonical_id") or "")
        }
        representative_by_id, existing_names_by_id = _existing_profile_representatives(
            profiles, identity_info
        )

        if candidate_incremental:
            query_keys = {
                profile.key
                for profile in profiles
                if profile.paper_ids & incremental_ids
            }
            exact_identity_keys = query_keys & set(existing_profile_ids)
            resolution_query_keys = query_keys - exact_identity_keys
            previous_communities_for_routing = (
                (previous_report.get("community") or {}).get("final") or {}
            )
            previous_membership = {
                str(key): str(value)
                for key, value in (
                    previous_communities_for_routing.get("membership") or {}
                ).items()
            }
            routed_candidates, community_routing_report = build_community_routes(
                profiles,
                routing_delta_progress,
                query_keys=resolution_query_keys,
                identity_info=identity_info,
                membership=previous_membership,
                top_n=config.incremental_community_top_n,
            )
            community_routing_report.update(
                {
                    "enabled": True,
                    "routing_version": config.incremental_routing_version,
                    "membership_available": bool(previous_membership),
                    "exact_registry_identity_count": len(exact_identity_keys),
                    "exact_registry_identity_keys": sorted(exact_identity_keys),
                }
            )
            selected_communities = {
                str(item.get("profile_key") or ""): list(
                    item.get("selected_communities") or []
                )
                for item in community_routing_report.get("routes") or []
            }
            representative_keys = set(representative_by_id.values())
            community_clusters: list[CandidateCluster] = []
            community_pair_reports: list[dict[str, Any]] = []
            for query_key in sorted(resolution_query_keys):
                if not selected_communities.get(query_key):
                    continue
                allowed = {
                    key
                    for key in routed_candidates.get(query_key, set())
                    if key in representative_keys or key in resolution_query_keys
                }
                pool_keys = allowed | {query_key}
                pool_profiles = [
                    profile
                    for profile in profiles
                    if profile.key in pool_keys
                ]
                if len(pool_profiles) < 2:
                    continue
                found, found_report, _ = discover_incremental_topk_candidates(
                    pool_profiles,
                    profile_vectors,
                    name_vectors if config.name_embedding_enabled else {},
                    query_keys={query_key},
                    name_top_k=min(config.name_top_k, config.candidate_top_k),
                    profile_top_k=min(config.profile_top_k, config.candidate_top_k),
                    name_min_similarity=max(
                        config.name_min_similarity, config.candidate_similarity_min
                    ),
                    profile_min_similarity=max(
                        config.profile_min_similarity, config.candidate_similarity_min
                    ),
                    forced_pairs=forced_pairs,
                    mutual_top_k_required=config.mutual_top_k_required,
                    previous_index=None,
                    source_prefix="community_",
                )
                community_clusters.extend(found)
                community_pair_reports.extend(found_report.get("pairs") or [])
            community_clusters = _merge_candidate_clusters(community_clusters)

            def run_incremental_canonicalization(
                candidate_clusters: list[CandidateCluster],
                *,
                reset_runtime: bool,
            ) -> CanonicalizationResult:
                return canonicalize_profiles(
                    profiles,
                    candidate_clusters,
                    preliminary_communities={},
                    existing_canonical_names=existing_names,
                    cache_path=decision_cache_path,
                    model=str(llm_settings.get("model") or ""),
                    schema_version=schema.version,
                    algorithm_version=config.algorithm_version,
                    base_url=str(llm_settings.get("base_url") or ""),
                    api_key=str(llm_settings.get("api_key") or ""),
                    request_timeout=int(
                        llm_settings.get("request_timeout")
                        or llm_settings.get("timeout")
                        or 300
                    ),
                    max_retries=config.llm_max_retries,
                    retry_base_delay=config.llm_retry_base_delay,
                    retry_max_delay=config.llm_retry_max_delay,
                    decision_provider=decision_provider,
                    resolution_mode=(
                        config.entity_resolution_mode
                        if entity_resolution_enabled
                        else "rules"
                    ),
                    approved_decisions=(
                        approved_decisions if entity_resolution_enabled else {}
                    ),
                    trusted_registry_pairs=trusted_registry_pairs,
                    existing_canonical_ids=existing_profile_ids,
                    existing_canonical_names_by_id=existing_names_by_id,
                    preserve_existing_groups=True,
                    reset_runtime_decisions=reset_runtime,
                    cache_mode=str(llm_settings.get("synonym_cache_mode") or "use"),
                    pair_concurrency_min=max(
                        1, int(llm_settings.get("pair_concurrency_min") or 4)
                    ),
                    pair_concurrency_max=max(
                        1, int(llm_settings.get("pair_concurrency_max") or 8)
                    ),
                    auto_apply_llm_only_same=config.auto_apply_llm_only_same,
                    profile_only_can_produce_same=config.profile_only_can_produce_same,
                    name_channel_required_for_same=config.name_channel_required_for_same,
                    same_name_similarity_min=config.same_name_similarity_min,
                    same_profile_similarity_min=config.same_profile_similarity_min,
                    require_head_term_compatibility=config.require_head_term_compatibility,
                    require_second_pass_contradiction_check=(
                        config.require_second_pass_contradiction_check
                    ),
                    max_same_component_size=config.max_same_component_size,
                    fail_on_multiple_existing_canonical_ids=(
                        config.fail_on_multiple_existing_canonical_ids
                    ),
                )

            incremental_preliminary = _timed_call(
                timing_provider,
                "entity_rules_edc_community",
                lambda: run_incremental_canonicalization(
                    community_clusters, reset_runtime=True
                ),
                metadata={"profile": config.pipeline_profile},
            )
            fallback_keys = (
                {
                    query_key
                    for query_key in resolution_query_keys
                    if not _query_has_unique_existing_same(
                        query_key, incremental_preliminary, existing_profile_ids
                    )
                }
                if config.global_fallback_enabled
                and config.incremental_global_fallback == "on_no_unique_same"
                else set()
            )
            index_keys = representative_keys | query_keys
            index_profiles = [
                profile for profile in profiles if profile.key in index_keys
            ]
            global_clusters_all, global_report, retrieval_index_to_write = (
                discover_incremental_topk_candidates(
                    index_profiles,
                    profile_vectors,
                    name_vectors if config.name_embedding_enabled else {},
                    query_keys=query_keys,
                    name_top_k=min(config.name_top_k, config.candidate_top_k),
                    profile_top_k=min(config.profile_top_k, config.candidate_top_k),
                    name_min_similarity=max(
                        config.name_min_similarity, config.candidate_similarity_min
                    ),
                    profile_min_similarity=max(
                        config.profile_min_similarity, config.candidate_similarity_min
                    ),
                    forced_pairs=forced_pairs,
                    mutual_top_k_required=config.mutual_top_k_required,
                    previous_index=retrieval_index_base,
                    source_prefix="global_",
                )
            )
            global_clusters = [
                cluster
                for cluster in global_clusters_all
                if set(cluster.member_keys) & fallback_keys
            ]
            incremental_global_cluster_count = len(global_clusters)
            topk_clusters = _merge_candidate_clusters(
                community_clusters, global_clusters
            )
            topk_report = {
                "strategy": "incremental_community_topk",
                "candidate_pair_count": len(topk_clusters),
                "name_candidate_pair_count": sum(
                    cluster.name_similarity is not None for cluster in topk_clusters
                ),
                "profile_candidate_pair_count": sum(
                    cluster.profile_similarity is not None for cluster in topk_clusters
                ),
                "overlap_pair_count": sum(
                    cluster.name_similarity is not None
                    and cluster.profile_similarity is not None
                    for cluster in topk_clusters
                ),
                "community_candidate_pair_count": len(community_clusters),
                "global_candidate_pair_count": len(global_clusters),
                "global_index_candidate_pair_count": len(global_clusters_all),
                "query_profile_count": len(query_keys),
                "resolution_query_count": len(resolution_query_keys),
                "exact_registry_identity_count": len(exact_identity_keys),
                "global_fallback_enabled": config.global_fallback_enabled,
                "global_required_count": int(
                    community_routing_report.get("global_required_count") or 0
                ),
                "global_fallback_count": len(fallback_keys),
                "global_fallback_reason": (
                    "no_unique_same" if fallback_keys
                    else "disabled" if not config.global_fallback_enabled
                    else "not_required"
                ),
                "global_fallback_profile_keys": sorted(fallback_keys),
                "old_old_candidate_count": 0,
                "community_pairs": community_pair_reports,
                "global": global_report,
                "parameters": global_report.get("parameters") or {},
            }
        else:
            topk_clusters, topk_report = _timed_call(
                timing_provider,
                "entity_candidate_recall",
                lambda: discover_topk_candidates(
                    profiles,
                    profile_vectors,
                    name_vectors if config.name_embedding_enabled else {},
                    name_top_k=min(config.name_top_k, config.candidate_top_k),
                    profile_top_k=min(config.profile_top_k, config.candidate_top_k),
                    name_min_similarity=max(
                        config.name_min_similarity, config.candidate_similarity_min
                    ),
                    profile_min_similarity=max(
                        config.profile_min_similarity, config.candidate_similarity_min
                    ),
                    forced_pairs=forced_pairs,
                    mutual_top_k_required=config.mutual_top_k_required,
                ),
                metadata={"profile": config.pipeline_profile},
            )
            retrieval_index_to_write = topk_report.pop("_retrieval_index", {})
        needs_dbscan = (
            not candidate_incremental
            and entity_resolution_enabled
            and config.candidate_strategy in {"dbscan", "hybrid"}
        )
        if not candidate_incremental and (
            needs_dbscan or config.dbscan_diagnostic_enabled
        ):
            try:
                profile_clusters, cluster_report = discover_candidate_clusters(
                    profiles,
                    profile_vectors,
                    eps=config.dbscan_eps,
                    min_samples=config.dbscan_min_samples,
                    max_cluster_size=config.max_cluster_size,
                )
            except Exception as exc:
                if needs_dbscan:
                    raise
                profile_clusters = []
                cluster_report = {
                    "cluster_count": 0,
                    "dependency_error": f"{type(exc).__name__}: {str(exc)[:500]}",
                }
            cluster_report.update(
                {
                    "enabled": True,
                    "diagnostic_only": not needs_dbscan,
                }
            )
            if (
                needs_dbscan
                and cluster_report.get("dependency_error")
                and config.constraint_mode == "enforce"
            ):
                raise RuntimeError(cluster_report["dependency_error"])

        if candidate_incremental:
            clusters = topk_clusters
            candidate_discovery = topk_report
        elif not entity_resolution_enabled:
            clusters = topk_clusters
            candidate_discovery = {
                **topk_report,
                "strategy": "legacy_synonym_map",
                "entity_resolution_skipped": True,
            }
        elif config.candidate_strategy == "dbscan":
            clusters, candidate_discovery = augment_with_name_embedding_candidates(
                profiles,
                profile_vectors,
                name_vectors if config.name_embedding_enabled else {},
                profile_clusters,
                review_threshold=config.name_embedding_review_threshold,
                high_threshold=config.name_embedding_high_threshold,
            )
            candidate_discovery["strategy"] = "dbscan"
        elif config.candidate_strategy == "hybrid":
            clusters = list(topk_clusters) + list(profile_clusters)
            candidate_discovery = {
                **topk_report,
                "strategy": "hybrid",
                "dbscan_cluster_count": len(profile_clusters),
            }
        else:
            clusters = topk_clusters
            candidate_discovery = topk_report
        candidate_discovery.update(
            {
                "name_embedding_enabled": config.name_embedding_enabled,
                "name_embedding_algorithm_version": config.name_embedding_algorithm_version,
                "profile_embedding_error": profile_embedding_error,
                "name_embedding_error": name_embedding_error,
                "baseline_recheck_pair_count": sum(
                    "baseline_synonym_recheck" in source.split("+")
                    for source in forced_pairs.values()
                ),
                "registry_recheck_pair_count": sum(
                    "prior_registry_recheck" in source.split("+")
                    for source in forced_pairs.values()
                ),
                "community_edc_request_count": (
                    incremental_preliminary.llm_request_count
                    if candidate_incremental and incremental_preliminary
                    else 0
                ),
            }
        )

        if candidate_incremental:
            assert incremental_preliminary is not None
            canonicalization = (
                incremental_preliminary
                if incremental_global_cluster_count == 0
                else _timed_call(
                    timing_provider,
                    "entity_rules_edc_global_fallback",
                    lambda: run_incremental_canonicalization(
                        clusters, reset_runtime=False
                    ),
                    metadata={"profile": config.pipeline_profile},
                )
            )
            if canonicalization is not incremental_preliminary:
                canonicalization.llm_request_count += (
                    incremental_preliminary.llm_request_count
                )
                canonicalization.llm_reviewed_count += (
                    incremental_preliminary.llm_reviewed_count
                )
                canonicalization.llm_failures += incremental_preliminary.llm_failures
                canonicalization.final_concurrency = max(
                    canonicalization.final_concurrency,
                    incremental_preliminary.final_concurrency,
                )
        else:
            canonicalization = _timed_call(
                timing_provider,
                "entity_rules_edc",
                lambda: canonicalize_profiles(
                    profiles,
                    clusters,
                    preliminary_communities={},
                    existing_canonical_names=existing_names,
                    cache_path=decision_cache_path,
                    model=str(llm_settings.get("model") or ""),
                    schema_version=schema.version,
                    algorithm_version=config.algorithm_version,
                    base_url=str(llm_settings.get("base_url") or ""),
                    api_key=str(llm_settings.get("api_key") or ""),
                    request_timeout=int(
                        llm_settings.get("request_timeout")
                        or llm_settings.get("timeout")
                        or 300
                    ),
                    max_retries=config.llm_max_retries,
                    retry_base_delay=config.llm_retry_base_delay,
                    retry_max_delay=config.llm_retry_max_delay,
                    decision_provider=decision_provider,
                    resolution_mode=(
                        config.entity_resolution_mode
                        if entity_resolution_enabled
                        else "rules"
                    ),
                    approved_decisions=(
                        approved_decisions if entity_resolution_enabled else {}
                    ),
                    trusted_registry_pairs=trusted_registry_pairs,
                    existing_canonical_ids=preferred_existing_ids,
                    cache_mode=str(llm_settings.get("synonym_cache_mode") or "use"),
                    pair_concurrency_min=max(
                        1, int(llm_settings.get("pair_concurrency_min") or 4)
                    ),
                    pair_concurrency_max=max(
                        1, int(llm_settings.get("pair_concurrency_max") or 8)
                    ),
                    auto_apply_llm_only_same=config.auto_apply_llm_only_same,
                    profile_only_can_produce_same=config.profile_only_can_produce_same,
                    name_channel_required_for_same=config.name_channel_required_for_same,
                    same_name_similarity_min=config.same_name_similarity_min,
                    same_profile_similarity_min=config.same_profile_similarity_min,
                    require_head_term_compatibility=config.require_head_term_compatibility,
                    require_second_pass_contradiction_check=(
                        config.require_second_pass_contradiction_check
                    ),
                    max_same_component_size=config.max_same_component_size,
                    fail_on_multiple_existing_canonical_ids=(
                        config.fail_on_multiple_existing_canonical_ids
                    ),
                ),
                metadata={"profile": config.pipeline_profile},
            )
        registry_result = _timed_call(
            timing_provider,
            "canonical_registry",
            lambda: (
                registry.register_incremental
                if candidate_incremental
                else registry.register
            )(
                profiles,
                canonicalization,
                baseline_entities=baseline.get("entities") or [],
                schema_version=schema.version,
                algorithm_version=config.algorithm_version,
                model=str(llm_settings.get("model") or ""),
                release_id=release_id or datetime.now().isoformat(timespec="seconds"),
                preferred_existing_ids=preferred_existing_ids,
            ),
            metadata={"profile": config.pipeline_profile},
        )

    valid_paper_ids = {
        str(record.get("paper_id") or "")
        for record in records
        if str(record.get("paper_id") or "").strip()
    }
    empty_communities = CommunityResult(membership={}, communities=[])
    provisional = _timed_call(
        timing_provider,
        "post_merge_check",
        lambda: build_constraint_bundle(
            validation.merged_progress,
            profiles,
            canonicalization,
            registry_result,
            empty_communities,
            validation_quarantine=validation.quarantine,
            schema_version=schema.version,
            algorithm_version=config.algorithm_version,
            schema=(schema if relation_constraints_enabled else None),
            valid_paper_ids=valid_paper_ids,
            require_evidence_locations=relation_constraints_enabled,
        ),
        metadata={"pass": "provisional"},
    )
    previous_communities = (
        (previous_report.get("community") or {}).get("final")
        if isinstance(previous_report, dict)
        else None
    )
    if config.leiden_audit_enabled:
        try:
            final_communities = detect_final_communities(
                provisional.bundle.get("entities") or [],
                provisional.bundle.get("relationships") or [],
                previous=previous_communities,
                seed=config.community_seed,
                min_jaccard=config.community_alignment_min_jaccard,
                mode="shadow",
            )
        except Exception as exc:
            final_communities = CommunityResult(
                membership={},
                communities=[],
                dependency_error=f"{type(exc).__name__}: {str(exc)[:500]}",
            )
    else:
        final_communities = empty_communities
    final_communities = _describe_communities(
        final_communities,
        provisional.bundle.get("entities") or [],
        records,
    )
    candidate_result = _timed_call(
        timing_provider,
        "post_merge_check",
        lambda: build_constraint_bundle(
            validation.merged_progress,
            profiles,
            canonicalization,
            registry_result,
            final_communities,
            validation_quarantine=validation.quarantine,
            schema_version=schema.version,
            algorithm_version=config.algorithm_version,
            schema=(schema if relation_constraints_enabled else None),
            valid_paper_ids=valid_paper_ids,
            require_evidence_locations=relation_constraints_enabled,
        ),
        metadata={"pass": "final"},
    )
    structure_audit = _timed_call(
        timing_provider,
        "structure_audit",
        lambda: build_structure_audit(
            candidate_result.bundle.get("entities") or [],
            candidate_result.bundle.get("relationships") or [],
            final_communities,
            previous=previous_communities,
        ),
    )
    schema_observations = collect_schema_observations(
        quarantine=validation.quarantine,
        relationships=candidate_result.bundle.get("relationships") or [],
        profiles=profiles,
        config=config,
    )
    schema_sidecar_request = {
        "mode": config.schema_discovery_mode,
        "observations_path": schema_observations_path.name,
        "output_path": schema_candidates_path.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "algorithm_version": config.algorithm_version,
        "schema_version": schema.version,
        "main_pipeline_executes_schema_discovery": False,
    }
    if schema_candidates_path.exists():
        schema_candidates_path.unlink()

    quality_gates = _quality_gates(
        candidate_result.bundle,
        valid_paper_ids,
        canonicalization=canonicalization,
        candidate_discovery=candidate_discovery,
        community_routing=community_routing_report,
        config=config,
    )
    candidate_result.bundle.setdefault("meta", {})["semantic_quality_gates"] = quality_gates
    candidate_result.bundle["quality_report"] = {
        "review_queue_size": len(canonicalization.review_queue),
        "quarantined_relationship_count": len(validation.quarantine + candidate_result.post_merge_quarantine),
        "evidence_exact_match_rate": quality_gates["evidence_exact_match_rate"],
    }
    _atomic_json(output_dir / "entity_resolution_gold_report.json", {
        key: quality_gates[key] for key in (
            "gold_pair_count", "gold_same_precision", "gold_same_recall",
            "gold_false_merge_count", "gold_confusion_matrix", "gold_category_confusion",
        )
    })
    if config.constraint_mode == "enforce" and not quality_gates["passed"]:
        raise ValueError(f"Constraint quality gate failed: {quality_gates}")
    candidate_summary = _baseline_summary(candidate_result.bundle)
    baseline_summary = _baseline_summary(baseline)
    after_metrics = _metrics_snapshot()
    current_relation_report = relation_normalization.report()
    if candidate_incremental:
        previous_relation_report = previous_report.get("relation_normalization") or {}
        relation_decisions = _merge_incremental_audit(
            list(previous_relation_report.get("decisions") or []),
            list(current_relation_report.get("decisions") or []),
            incremental_ids,
        )
        relation_normalization_report = {
            **current_relation_report,
            "reviewed_count": len(relation_decisions),
            "decisions": relation_decisions,
            "incremental_current": current_relation_report,
        }
    else:
        relation_normalization_report = current_relation_report
    review_queue_items = (
        _merge_incremental_audit(
            list((previous_report.get("review_queue") or {}).get("items") or []),
            canonicalization.review_queue,
            incremental_ids,
        )
        if candidate_incremental
        else list(canonicalization.review_queue)
    )
    combined_quarantine = _merge_incremental_audit(
        [],
        validation.quarantine + candidate_result.post_merge_quarantine,
        set(),
    )
    report = {
        "mode": config.constraint_mode,
        "pipeline_profile": config.pipeline_profile,
        "executed": True,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "schema_discovery_mode": config.schema_discovery_mode,
        "schema_version": schema.version,
        "algorithm_version": config.algorithm_version,
        "state_fingerprint": state_fingerprint,
        "config": {
            **config.as_dict(),
            "embedding_cache_path": str(embedding_cache_path),
            "decision_cache_path": str(decision_cache_path),
        },
        "branches": {
            "shared_raw_progress": {
                "path": str(raw_progress_path),
                "sha256": hashlib.sha256(raw_progress_path.read_bytes()).hexdigest(),
            },
            "relationship_constraints_enabled": relation_constraints_enabled,
            "entity_resolution_enabled": entity_resolution_enabled,
            "entity_resolution_scope": (
                "incremental_community_then_global_fallback"
                if candidate_incremental
                else "global_once"
            ),
        },
        "incremental": {
            "requested": incremental_enabled,
            "executed": candidate_incremental,
            "full_rebuild": bool(incremental_enabled and not candidate_incremental),
            "fallback_reasons": incremental_fallback_reasons,
            "new_paper_ids": sorted(incremental_ids),
            "affected_top_themes": sorted(
                str(value) for value in (affected_themes or set()) if str(value)
            ),
            "delta_progress_path": (
                str(delta_progress_path) if incremental_enabled else ""
            ),
            "retrieval_index_path": str(retrieval_index_path),
            "retrieval_index_rebuild_reason": retrieval_index_rebuild_reason,
            "routing_version": config.incremental_routing_version,
            "delta_keyword_paper_count": len(
                delta_progress.get("all_keywords") or {}
            ),
            "delta_relationship_count": len(
                delta_progress.get("all_structured_relationships") or []
            ),
            "old_relationship_rechecked_count": 0 if candidate_incremental else None,
            "old_old_entity_candidate_count": (
                int(candidate_discovery.get("old_old_candidate_count") or 0)
                if candidate_incremental
                else None
            ),
        },
        "community_routing": community_routing_report,
        "baseline": baseline_summary,
        "candidate": candidate_summary,
        "delta": {
            key: candidate_summary.get(key, 0) - baseline_summary.get(key, 0)
            for key in sorted(set(baseline_summary) | set(candidate_summary))
        },
        "validation": validation.report(),
        "relation_normalization": relation_normalization_report,
        "quarantine": combined_quarantine,
        "soft_warnings": validation.warnings,
        "profiles": profile_manifest(profiles),
        "embedding": {
            **profile_embedding_stats,
            "error": profile_embedding_error,
            "profile": {
                **profile_embedding_stats,
                "error": profile_embedding_error,
            },
            "name": {
                **name_embedding_stats,
                "enabled": config.name_embedding_enabled,
                "algorithm_version": config.name_embedding_algorithm_version,
                "error": name_embedding_error,
            },
        },
        "dbscan": {
            **cluster_report,
            "clusters": [
                cluster.as_dict({profile.key: profile for profile in profiles})
                for cluster in profile_clusters
            ],
        },
        "candidate_discovery": {
            **candidate_discovery,
            "clusters": [
                cluster.as_dict({profile.key: profile for profile in profiles})
                for cluster in clusters
            ],
        },
        "edc": canonicalization.report({profile.key: profile for profile in profiles}),
        "review_queue": {
            "path": str(review_queue_path),
            "count": len(review_queue_items),
            "approval_file": str(config.approved_entity_decisions_path),
            "items": review_queue_items,
        },
        "synonym_differences": _synonym_differences(
            baseline, candidate_result.bundle.get("synonym_map") or {}
        ),
        "registry": {
            "path": str(registry_path),
            "active_entity_count": len(registry_result.entities),
            "stable_id_count": len({entity.canonical_id for entity in registry_result.entities}),
        },
        "community": {
            "role": "post_merge_audit_only",
            "changes_graph": False,
            "final": final_communities.as_dict(),
            "anomaly_count": len(structure_audit.get("warnings") or []),
        },
        "structure_audit": {
            "path": str(structure_audit_path),
            "warning_count": len(structure_audit.get("warnings") or []),
            "dependency_error": structure_audit.get("dependency_error") or "",
            "supernode_count": len(structure_audit.get("supernodes") or []),
            "cross_community_bridge_count": structure_audit.get(
                "cross_community_bridge_count", 0
            ),
            "community_change_count": structure_audit.get(
                "community_change_count", 0
            ),
            "warnings": structure_audit.get("warnings") or [],
        },
        "schema_observations": {
            "path": str(schema_observations_path),
            "observation_count": schema_observations.get("observation_count", 0),
            "qualified_count": schema_observations.get("qualified_count", 0),
        },
        "schema_sidecar": {
            "request_path": str(schema_sidecar_request_path),
            "mode": config.schema_discovery_mode,
            "executed_in_main_pipeline": False,
            "command": f"python schema_evolution.py --request {schema_sidecar_request_path}",
        },
        "quality_gates": quality_gates,
        "performance": _counter_delta(after_metrics, before_metrics),
        "publication": {
            "shadow_publishes": "baseline",
            "enforce_publishes": "constrained",
        },
    }
    _atomic_json(candidate_cross_path, candidate_result.bundle)
    _atomic_json(
        retrieval_index_path,
        {
            "routing_version": config.incremental_routing_version,
            "state_fingerprint": state_fingerprint["sha256"],
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "name": retrieval_index_to_write.get("name") or {},
            "profile": retrieval_index_to_write.get("profile") or {},
        },
    )
    _atomic_json(
        review_queue_path,
        {
            "algorithm_version": config.algorithm_version,
            "schema_version": schema.version,
            "count": len(review_queue_items),
            "items": review_queue_items,
        },
    )
    _atomic_json(structure_audit_path, structure_audit)
    _atomic_json(schema_observations_path, schema_observations)
    _atomic_json(schema_sidecar_request_path, schema_sidecar_request)
    _atomic_json(report_path, report)
    return ConstraintResult(
        mode=config.constraint_mode,
        candidate_cross_bundle_path=candidate_cross_path,
        report_path=report_path,
        schema_candidates_path=None,
        registry_path=registry_path,
        report=report,
        review_queue_path=review_queue_path,
        structure_audit_path=structure_audit_path,
        schema_observations_path=schema_observations_path,
        schema_sidecar_request_path=schema_sidecar_request_path,
        raw_progress_path=raw_progress_path,
    )
