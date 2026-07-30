from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from .candidates import discover_topk_candidates
from .canonicalization import canonicalize_profiles
from .config import config_path, load_config
from .embeddings import load_name_embeddings, load_profile_embeddings
from .entity_rules import load_approved_entity_decisions
from .output_store import build_canonical_progress, write_legacy_compatible_outputs
from .profiles import EntityProfile, build_entity_profiles, profile_manifest
from .registry import CanonicalRegistry, RegistryResult
from .validation import atomic_json, read_json


@dataclass(frozen=True)
class ResolutionRunResult:
    report_path: Path
    decisions_path: Path
    review_queue_path: Path
    canonical_progress_path: Path
    canonical_ids_path: Path


def _rules_hash(approved_path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(Path(__file__).with_name("entity_rules.py").read_bytes())
    if approved_path.is_file():
        digest.update(approved_path.read_bytes())
    return digest.hexdigest()


def _registry_context(
    registry_path: Path, profiles: list[EntityProfile]
) -> tuple[
    set[tuple[str, str]],
    dict[str, dict[str, str]],
    dict[tuple[str, str], str],
]:
    if not registry_path.is_file():
        return set(), {}, {}
    with CanonicalRegistry(registry_path) as registry:
        existing_names = registry.existing_canonical_names()
        identities = registry.profile_identity_info(profiles)
    by_id: dict[str, list[str]] = {}
    for key, info in identities.items():
        canonical_id = str(info.get("canonical_id") or "")
        if canonical_id:
            by_id.setdefault(canonical_id, []).append(key)
    forced: dict[tuple[str, str], str] = {}
    for keys in by_id.values():
        for pair in combinations(sorted(keys), 2):
            forced[pair] = "registry_alias"
    return existing_names, identities, forced


def _provisional_ids(
    profiles: list[EntityProfile], canonical_by_profile: dict[str, str]
) -> dict[str, str]:
    profiles_by_key = {profile.key: profile for profile in profiles}
    result: dict[str, str] = {}
    for profile in profiles:
        canonical = profiles_by_key[canonical_by_profile[profile.key]].name
        canonical_id = "entity:" + hashlib.sha256(
            f"{profile.entity_type}\0{canonical.casefold()}".encode("utf-8")
        ).hexdigest()[:20]
        existing = result.get(canonical)
        result[canonical] = (
            canonical_id
            if existing is None or existing == canonical_id
            else ""
        )
    return result


def _registry_name_ids(
    registered: RegistryResult,
    profiles: list[EntityProfile],
) -> dict[str, str]:
    result: dict[str, str] = {}
    for profile in profiles:
        canonical_id = registered.profile_to_id.get(profile.key, "")
        canonical_name = registered.profile_to_name.get(profile.key, profile.name)
        if canonical_id:
            existing = result.get(canonical_name)
            result[canonical_name] = (
                canonical_id
                if existing is None or existing == canonical_id
                else ""
            )
    return result


def run_multiview_resolution(
    progress_path: str | Path,
    *,
    structured_path: str | Path | None,
    config_file: str | Path | None,
    registry_path: str | Path,
    embedding_cache_path: str | Path,
    decision_cache_path: str | Path,
    cache_mode: str,
    llm_settings: dict[str, Any],
    scope: str,
    update_registry: bool,
    baseline_bundle_path: str | Path | None = None,
    embedding_provider: Any = None,
    decision_provider: Any = None,
) -> ResolutionRunResult:
    source = Path(progress_path).expanduser().resolve()
    run_dir = source.parent
    print(f"[synonym-resolution] start scope={scope}", flush=True)
    progress = read_json(source, {})
    if not isinstance(progress, dict):
        raise ValueError(f"Progress must be a JSON object: {source}")
    structured = read_json(structured_path, []) if structured_path else []
    if not isinstance(structured, list):
        raise ValueError("Structured AcademicMap records must be a JSON list")
    config = load_config(config_file)
    active_config_path = config_path(config_file)
    approved_path = Path(config.approved_decisions_file)
    if not approved_path.is_absolute():
        approved_path = active_config_path.parent / approved_path
    approved = load_approved_entity_decisions(approved_path)

    profiles = build_entity_profiles(
        progress,
        structured,
        max_contexts=config.profile_max_contexts,
        context_max_chars=config.profile_context_max_chars,
        max_neighbors=config.profile_max_neighbors,
    )
    registry_file = Path(registry_path).expanduser().resolve()
    existing_names, identities, forced_pairs = _registry_context(registry_file, profiles)
    existing_ids = {
        key: str(info.get("canonical_id") or "") for key, info in identities.items()
    }
    trusted_pairs = set(forced_pairs)

    common_embedding = {
        "cache_path": embedding_cache_path,
        "model": str(llm_settings.get("embedding_model") or "mxbai-embed-large"),
        "base_url": str(llm_settings.get("embedding_base_url") or ""),
        "api_key": str(llm_settings.get("embedding_api_key") or "ollama"),
        "request_timeout": int(llm_settings.get("timeout") or 240),
        "max_retries": 7,
        "retry_base_delay": 2.0,
        "retry_max_delay": 60.0,
        "provider": embedding_provider,
        "batch_size": config.embedding_batch_size,
    }
    profile_vectors, profile_embedding_stats = load_profile_embeddings(
        profiles, **common_embedding
    )
    name_vectors, name_embedding_stats = load_name_embeddings(
        profiles,
        algorithm_version="name-embedding-v1",
        **common_embedding,
    )
    candidates, candidate_report = discover_topk_candidates(
        profiles,
        profile_vectors,
        name_vectors,
        name_top_k=config.name_top_k,
        profile_top_k=config.profile_top_k,
        name_min_similarity=config.name_min_similarity,
        profile_min_similarity=config.profile_min_similarity,
        forced_pairs=forced_pairs,
    )
    canonicalization = canonicalize_profiles(
        profiles,
        candidates,
        existing_canonical_names=existing_names,
        cache_path=decision_cache_path,
        cache_mode=cache_mode,
        model=str(llm_settings.get("model") or "deepseek-v4-pro"),
        schema_version=config.schema_version,
        algorithm_version=config.algorithm_version,
        rules_sha256=_rules_hash(approved_path),
        base_url=str(llm_settings.get("base_url") or ""),
        api_key=str(llm_settings.get("api_key") or "ollama"),
        request_timeout=int(llm_settings.get("timeout") or 240),
        max_retries=7,
        retry_base_delay=2.0,
        retry_max_delay=60.0,
        pair_concurrency_min=max(1, int(llm_settings.get("pair_concurrency_min") or 4)),
        pair_concurrency_max=max(1, int(llm_settings.get("pair_concurrency_max") or 8)),
        decision_provider=decision_provider,
        approved_decisions=approved,
        trusted_registry_pairs=trusted_pairs,
        existing_canonical_ids=existing_ids,
    )

    profiles_by_key = {profile.key: profile for profile in profiles}
    baseline_bundle = read_json(baseline_bundle_path, {}) if baseline_bundle_path else {}
    baseline_entities = (
        (baseline_bundle.get("entities") or [])
        if isinstance(baseline_bundle, dict)
        else []
    )
    if update_registry:
        registry_file.parent.mkdir(parents=True, exist_ok=True)
        with CanonicalRegistry(registry_file) as registry:
            registered = registry.register(
                profiles,
                canonicalization,
                baseline_entities=baseline_entities,
                schema_version=config.schema_version,
                algorithm_version=config.algorithm_version,
                model=str(llm_settings.get("model") or "deepseek-v4-pro"),
                release_id=f"{scope}:{profile_manifest(profiles)['manifest_sha256'][:16]}",
                preferred_existing_ids=existing_ids,
            )
        canonical_ids = _registry_name_ids(registered, profiles)
    else:
        canonical_ids = _provisional_ids(profiles, canonicalization.canonical_by_profile)

    valid_paper_ids = {
        str(record.get("paper_id") or "")
        for record in structured
        if str(record.get("paper_id") or "").strip()
    }
    canonical_progress, postcheck = build_canonical_progress(
        progress,
        profiles=profiles,
        alias_map=canonicalization.alias_map,
        canonical_ids=canonical_ids,
        valid_paper_ids=valid_paper_ids,
        relation_ontology_path=Path(__file__).parents[1] / "ontology_relations.yaml",
    )
    write_legacy_compatible_outputs(
        run_dir,
        progress,
        canonical_progress,
        canonicalization.alias_map,
    )

    report = {
        "format": "academicmap_synonym_resolution_v1",
        "scope": scope,
        "algorithm_version": config.algorithm_version,
        "profile_manifest": profile_manifest(profiles),
        "embedding": {
            "name_channel": name_embedding_stats,
            "profile_channel": profile_embedding_stats,
        },
        "candidates": candidate_report,
        "resolution": canonicalization.report(profiles_by_key),
        "postcheck": postcheck,
        "canonical_id_conflicts": sorted(
            name for name, canonical_id in canonical_ids.items() if not canonical_id
        ),
        "outputs": {
            "raw_progress": str(source),
            "canonical_progress": str(run_dir / "progress.canonicalized.json"),
            "registry": str(registry_file),
        },
    }
    report_path = run_dir / "synonym_resolution_report.json"
    decisions_path = run_dir / "synonym_pair_decisions.json"
    review_path = run_dir / "review_queue.json"
    ids_path = run_dir / "canonical_ids.json"
    atomic_json(report_path, report)
    atomic_json(decisions_path, canonicalization.decisions)
    atomic_json(review_path, canonicalization.review_queue)
    atomic_json(ids_path, canonical_ids)
    atomic_json(run_dir / "entity_profiles.json", [profile.as_dict() for profile in profiles])
    print(
        "[synonym-resolution] completed "
        f"scope={scope} profiles={len(profiles)} "
        f"candidates={candidate_report['candidate_pair_count']} "
        f"merged={report['resolution']['merged_profile_count']}",
        flush=True,
    )
    return ResolutionRunResult(
        report_path=report_path,
        decisions_path=decisions_path,
        review_queue_path=review_path,
        canonical_progress_path=run_dir / "progress.canonicalized.json",
        canonical_ids_path=ids_path,
    )
