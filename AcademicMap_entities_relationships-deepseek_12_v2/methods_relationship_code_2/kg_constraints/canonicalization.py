from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from entity_resolution.canonicalization import (
    CanonicalizationResult,
    DecisionProvider,
    clear_runtime_decisions,
    canonicalize_profiles as _canonicalize_profiles,
)

from .candidates import CandidateCluster
from .profiles import EntityProfile


def _rules_hash(approved_decisions: dict[str, str] | None) -> str:
    digest = hashlib.sha256()
    digest.update(
        (Path(__file__).parents[1] / "entity_resolution" / "entity_rules.py").read_bytes()
    )
    digest.update(
        json.dumps(
            approved_decisions or {},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    return digest.hexdigest()


def canonicalize_profiles(
    profiles: list[EntityProfile],
    clusters: list[CandidateCluster],
    *,
    preliminary_communities: dict[str, str] | None = None,
    existing_canonical_names: set[tuple[str, str]],
    cache_path: str | Path,
    model: str,
    schema_version: str,
    algorithm_version: str,
    base_url: str,
    api_key: str,
    request_timeout: int,
    max_retries: int,
    retry_base_delay: float,
    retry_max_delay: float,
    decision_provider: DecisionProvider | None = None,
    resolution_mode: str = "rules_llm",
    approved_decisions: dict[str, str] | None = None,
    trusted_registry_pairs: set[tuple[str, str]] | None = None,
    existing_canonical_ids: dict[str, str] | None = None,
    existing_canonical_names_by_id: dict[str, str] | None = None,
    preserve_existing_groups: bool = False,
    reset_runtime_decisions: bool = True,
    cache_mode: str = "use",
    pair_concurrency_min: int = 4,
    pair_concurrency_max: int = 8,
    auto_apply_llm_only_same: bool = False,
    profile_only_can_produce_same: bool = False,
    name_channel_required_for_same: bool = True,
    same_name_similarity_min: float = 0.90,
    same_profile_similarity_min: float = 0.75,
    require_head_term_compatibility: bool = True,
    require_second_pass_contradiction_check: bool = True,
    max_same_component_size: int = 5,
    fail_on_multiple_existing_canonical_ids: bool = True,
) -> CanonicalizationResult:
    del preliminary_communities
    # DeepSeek 10 resolves all candidate pairs in one global call. Reset the
    # process-local map here so it never leaks decisions across separate runs.
    if reset_runtime_decisions:
        clear_runtime_decisions()
    return _canonicalize_profiles(
        profiles,
        clusters,
        existing_canonical_names=existing_canonical_names,
        cache_path=cache_path,
        cache_mode=cache_mode,
        model=model,
        schema_version=schema_version,
        algorithm_version=algorithm_version,
        rules_sha256=_rules_hash(approved_decisions),
        base_url=base_url,
        api_key=api_key,
        request_timeout=request_timeout,
        max_retries=max_retries,
        retry_base_delay=retry_base_delay,
        retry_max_delay=retry_max_delay,
        pair_concurrency_min=max(1, int(pair_concurrency_min)),
        pair_concurrency_max=max(
            max(1, int(pair_concurrency_min)), int(pair_concurrency_max)
        ),
        decision_provider=decision_provider,
        resolution_mode=resolution_mode,
        approved_decisions=approved_decisions,
        trusted_registry_pairs=trusted_registry_pairs,
        existing_canonical_ids=existing_canonical_ids,
        existing_canonical_names_by_id=existing_canonical_names_by_id,
        preserve_existing_groups=preserve_existing_groups,
        auto_apply_llm_only_same=auto_apply_llm_only_same,
        profile_only_can_produce_same=profile_only_can_produce_same,
        name_channel_required_for_same=name_channel_required_for_same,
        same_name_similarity_min=same_name_similarity_min,
        same_profile_similarity_min=same_profile_similarity_min,
        require_head_term_compatibility=require_head_term_compatibility,
        require_second_pass_contradiction_check=require_second_pass_contradiction_check,
        max_same_component_size=max_same_component_size,
        fail_on_multiple_existing_canonical_ids=fail_on_multiple_existing_canonical_ids,
    )


__all__ = [
    "CanonicalizationResult",
    "DecisionProvider",
    "canonicalize_profiles",
    "clear_runtime_decisions",
]
