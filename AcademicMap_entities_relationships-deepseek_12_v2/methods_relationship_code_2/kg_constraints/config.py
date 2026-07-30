from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PACKAGE_DIR / "configs" / "precision_first_v2.yaml"
DEFAULT_APPROVED_SCHEMA_PATH = PACKAGE_DIR / "approved_schema_extensions.yaml"
DEFAULT_RELATION_ALIASES_PATH = PACKAGE_DIR / "relation_aliases.yaml"
DEFAULT_APPROVED_ENTITY_DECISIONS_PATH = PACKAGE_DIR / "approved_entity_decisions.yaml"
VALID_CONSTRAINT_MODES = {"off", "shadow", "enforce"}
VALID_SCHEMA_DISCOVERY_MODES = {"off", "local", "llm"}
VALID_ENTITY_RESOLUTION_MODES = {"off", "rules", "rules_llm"}
VALID_CANDIDATE_STRATEGIES = {"topk", "dbscan", "hybrid"}
VALID_INCREMENTAL_GLOBAL_FALLBACKS = {"disabled", "on_no_unique_same"}
VALID_PIPELINE_PROFILES = {
    "baseline",
    "synonym_only",
    "relation_only",
    "rules",
    "full",
}


@dataclass(frozen=True)
class ConstraintConfig:
    pipeline_profile: str = "full"
    constraint_mode: str = "shadow"
    schema_discovery_mode: str = "local"
    entity_resolution_mode: str = "rules_llm"
    candidate_strategy: str = "topk"
    embedding_model: str = "mxbai-embed-large"
    name_embedding_enabled: bool = True
    name_embedding_review_threshold: float = 0.60
    name_embedding_high_threshold: float = 0.85
    name_embedding_algorithm_version: str = "name-candidates-v1"
    name_top_k: int = 8
    profile_top_k: int = 8
    name_min_similarity: float = 0.60
    profile_min_similarity: float = 0.60
    candidate_top_k: int = 8
    candidate_similarity_min: float = 0.60
    mutual_top_k_required: bool = True
    auto_apply_deterministic_same: bool = True
    auto_apply_registry_same: bool = True
    auto_apply_human_approved_same: bool = True
    auto_apply_llm_only_same: bool = False
    profile_only_can_produce_same: bool = False
    name_channel_required_for_same: bool = True
    same_name_similarity_min: float = 0.90
    same_profile_similarity_min: float = 0.75
    require_head_term_compatibility: bool = True
    require_second_pass_contradiction_check: bool = True
    max_same_component_size: int = 5
    fail_on_multiple_existing_canonical_ids: bool = True
    preserve_non_transitive_merging: bool = True
    dbscan_diagnostic_enabled: bool = False
    dbscan_eps: float = 0.40
    dbscan_min_samples: int = 2
    max_cluster_size: int = 20
    relation_candidate_limit: int = 5
    relation_candidate_min_papers: int = 5
    subtype_candidate_min_mentions: int = 10
    subtype_candidate_min_papers: int = 5
    schema_evidence_pass_rate: float = 1.0
    schema_domain_range_rate: float = 0.90
    schema_mean_similarity: float = 0.75
    community_seed: int = 42
    community_alignment_min_jaccard: float = 0.50
    leiden_audit_enabled: bool = True
    community_dependency_preflight: bool = False
    llm_max_retries: int = 7
    llm_retry_base_delay: float = 2.0
    llm_retry_max_delay: float = 60.0
    algorithm_version: str = "deepseek10-global-resolution-v1"
    approved_schema_path: str = str(DEFAULT_APPROVED_SCHEMA_PATH)
    relation_aliases_path: str = str(DEFAULT_RELATION_ALIASES_PATH)
    approved_entity_decisions_path: str = str(DEFAULT_APPROVED_ENTITY_DECISIONS_PATH)
    embedding_cache_path: str = ""
    decision_cache_path: str = ""
    incremental_resolution_enabled: bool = True
    incremental_community_top_n: int = 2
    incremental_global_fallback: str = "disabled"
    global_fallback_enabled: bool = False
    allow_explicit_global_fallback_override: bool = True
    incremental_routing_version: str = "community-delta-v1"

    def validate(self) -> "ConstraintConfig":
        if self.pipeline_profile not in VALID_PIPELINE_PROFILES:
            raise ValueError(f"Unsupported pipeline profile: {self.pipeline_profile}")
        if self.constraint_mode not in VALID_CONSTRAINT_MODES:
            raise ValueError(f"Unsupported constraint mode: {self.constraint_mode}")
        if self.schema_discovery_mode not in VALID_SCHEMA_DISCOVERY_MODES:
            raise ValueError(
                f"Unsupported schema discovery mode: {self.schema_discovery_mode}"
            )
        if self.entity_resolution_mode not in VALID_ENTITY_RESOLUTION_MODES:
            raise ValueError(
                f"Unsupported entity resolution mode: {self.entity_resolution_mode}"
            )
        if self.candidate_strategy not in VALID_CANDIDATE_STRATEGIES:
            raise ValueError(f"Unsupported candidate strategy: {self.candidate_strategy}")
        if not isinstance(self.name_embedding_enabled, bool):
            raise ValueError("name_embedding_enabled must be a boolean")
        if not (
            0.0
            <= self.name_embedding_review_threshold
            <= self.name_embedding_high_threshold
            <= 1.0
        ):
            raise ValueError(
                "name embedding thresholds must satisfy "
                "0 <= review_threshold <= high_threshold <= 1"
            )
        if self.name_embedding_enabled and not self.name_embedding_algorithm_version.strip():
            raise ValueError("name_embedding_algorithm_version must not be empty")
        if self.name_top_k < 1 or self.profile_top_k < 1:
            raise ValueError("top-k values must be positive")
        if self.candidate_top_k < 1:
            raise ValueError("candidate_top_k must be positive")
        if self.max_same_component_size < 2:
            raise ValueError("max_same_component_size must be at least 2")
        for name in (
            "mutual_top_k_required",
            "auto_apply_deterministic_same",
            "auto_apply_registry_same",
            "auto_apply_human_approved_same",
            "auto_apply_llm_only_same",
            "profile_only_can_produce_same",
            "name_channel_required_for_same",
            "require_head_term_compatibility",
            "require_second_pass_contradiction_check",
            "fail_on_multiple_existing_canonical_ids",
            "preserve_non_transitive_merging",
            "global_fallback_enabled",
            "community_dependency_preflight",
            "allow_explicit_global_fallback_override",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        for name in (
            "name_min_similarity",
            "profile_min_similarity",
            "candidate_similarity_min",
            "same_name_similarity_min",
            "same_profile_similarity_min",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not isinstance(self.dbscan_diagnostic_enabled, bool):
            raise ValueError("dbscan_diagnostic_enabled must be a boolean")
        if not isinstance(self.leiden_audit_enabled, bool):
            raise ValueError("leiden_audit_enabled must be a boolean")
        if not isinstance(self.incremental_resolution_enabled, bool):
            raise ValueError("incremental_resolution_enabled must be a boolean")
        if self.incremental_community_top_n < 1:
            raise ValueError("incremental_community_top_n must be positive")
        if self.incremental_global_fallback not in VALID_INCREMENTAL_GLOBAL_FALLBACKS:
            raise ValueError(
                "Unsupported incremental_global_fallback: "
                f"{self.incremental_global_fallback}"
            )
        if not self.incremental_routing_version.strip():
            raise ValueError("incremental_routing_version must not be empty")
        if not 0.0 < self.dbscan_eps <= 2.0:
            raise ValueError("dbscan_eps must be in (0, 2]")
        if self.dbscan_min_samples < 2:
            raise ValueError("dbscan_min_samples must be at least 2")
        if self.max_cluster_size < 2:
            raise ValueError("max_cluster_size must be at least 2")
        if self.relation_candidate_limit < 1:
            raise ValueError("relation_candidate_limit must be positive")
        for name in (
            "schema_evidence_pass_rate",
            "schema_domain_range_rate",
            "schema_mean_similarity",
            "community_alignment_min_jaccard",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        return self

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def feature_flags(self) -> dict[str, bool]:
        return {
            "relationship_constraints_enabled": self.pipeline_profile
            in {"relation_only", "rules", "full"},
            "entity_resolution_enabled": self.pipeline_profile
            in {"synonym_only", "rules", "full"},
            "entity_edc_enabled": self.pipeline_profile
            in {"synonym_only", "full"},
        }

    def version_hash(self) -> str:
        payload = json.dumps(self.as_dict(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Constraint config is missing: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Constraint config must be a mapping: {path}")
    return payload


def load_constraint_config(
    path: str | Path | None = None,
    *,
    constraint_mode: str | None = None,
    schema_discovery_mode: str | None = None,
    pipeline_profile: str | None = None,
) -> ConstraintConfig:
    config_path = Path(path).expanduser().resolve() if path else DEFAULT_CONFIG_PATH
    raw = _load_yaml(config_path)
    allowed = {field.name for field in fields(ConstraintConfig)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown constraint config keys: {unknown}")
    values = dict(raw)
    if "pipeline_profile" not in values and pipeline_profile is None:
        values["pipeline_profile"] = {
            "off": "relation_only",
            "rules": "rules",
            "rules_llm": "full",
        }.get(str(values.get("entity_resolution_mode") or "rules_llm"), "full")
    if constraint_mode is not None:
        values["constraint_mode"] = constraint_mode
    if schema_discovery_mode is not None:
        values["schema_discovery_mode"] = schema_discovery_mode
    if pipeline_profile is not None:
        values["pipeline_profile"] = pipeline_profile
    if pipeline_profile is not None or "pipeline_profile" in raw:
        active_profile = str(values.get("pipeline_profile") or "full")
        if active_profile == "baseline":
            values["constraint_mode"] = "off"
            values["entity_resolution_mode"] = "off"
        elif active_profile == "relation_only":
            values["entity_resolution_mode"] = "off"
        elif active_profile == "rules":
            values["entity_resolution_mode"] = "rules"
        elif active_profile in {"synonym_only", "full"}:
            values["entity_resolution_mode"] = "rules_llm"
    for key in (
        "constraint_mode",
        "schema_discovery_mode",
        "entity_resolution_mode",
    ):
        if values.get(key) is False:
            values[key] = "off"
    for key in (
        "approved_schema_path",
        "relation_aliases_path",
        "approved_entity_decisions_path",
    ):
        value = str(values.get(key) or "").strip()
        if value and not Path(value).is_absolute():
            values[key] = str((config_path.parent / value).resolve())
    return ConstraintConfig(**values).validate()
