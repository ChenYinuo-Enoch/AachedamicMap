from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "methods_relationship_code_2"))

from entity_resolution.canonicalization import CanonicalizationResult
from entity_resolution.profiles import EntityProfile
from kg_constraints.bundle import build_constraint_bundle
from kg_constraints.community import CommunityResult
from kg_constraints.registry import RegisteredEntity, RegistryResult


def test_entity_states_and_connected_only_default_graph() -> None:
    names = {
        "a": ("Alpha Model", "Model"),
        "b": ("Beta Method", "Method"),
        "c": ("Mentioned Dataset", "Object"),
        "u": ("Unresolved Method", "Method"),
        "q": ("Quarantined Method", "Method"),
    }
    profiles = [
        EntityProfile(key=key, name=name, entity_type=entity_type, paper_ids={"p1"})
        for key, (name, entity_type) in names.items()
    ]
    canonicalization = CanonicalizationResult(
        canonical_by_profile={key: key for key in names},
        groups={key: [key] for key in names},
        alias_map={},
        decisions=[],
        ambiguous_clusters=[],
        cache_hits=0,
        llm_failures=0,
        review_queue=[{"reason": "manual_review", "member_profile_key": "u"}],
    )
    entities = [
        RegisteredEntity(
            canonical_id=f"entity:{key}", canonical_name=name, core_type=entity_type,
            subtype="", status="active", aliases=(name,), paper_ids=("p1",), mention_count=1,
        )
        for key, (name, entity_type) in names.items()
    ]
    registry = RegistryResult(
        entities=entities,
        profile_to_id={key: f"entity:{key}" for key in names},
        profile_to_name={key: name for key, (name, _) in names.items()},
    )
    span = {
        "source_mention": {"text": "Alpha Model", "start": 0, "end": 11},
        "relation_trigger": {"text": "uses", "start": 12, "end": 16},
        "target_mention": {"text": "Beta Method", "start": 17, "end": 28},
        "sentence_id": 0,
        "sentence_text": "Alpha Model uses Beta Method.",
        "evidence_source": "title_or_abstract",
        "exact_match": True,
    }
    progress = {
        "all_keywords": {"1": {
            "academic_paper_id": "p1", "title": "Alpha Model uses Beta Method",
            "keywords": [value[0] for value in names.values()],
            "ontology": {name: entity_type for name, entity_type in names.values()},
        }},
        "all_structured_relationships": [{
            "source": "Alpha Model", "source_type": "Model", "relation": "uses",
            "canonical_relation": "uses", "target": "Beta Method", "target_type": "Method",
            "paper_id": "p1", "paper_ids": ["p1"], "evidence": "Alpha Model uses Beta Method",
            "evidence_text": "Alpha Model uses Beta Method", "evidence_locations": [{
                "field": "title", "sentence_index": 0, "start_char": 0, "end_char": 28,
                "text": "Alpha Model uses Beta Method",
            }],
            "evidence_span": span, "evidence_status": "verified",
        }],
    }
    result = build_constraint_bundle(
        progress, profiles, canonicalization, registry,
        CommunityResult(membership={}, communities=[]),
        validation_quarantine=[{"source": "Quarantined Method", "target": "Unknown"}],
        schema_version="v2", algorithm_version="v2", valid_paper_ids={"p1"},
    )
    states = {item["name"]: item["entity_state"] for item in result.bundle["entities"]}
    assert states == {
        "Alpha Model": "connected",
        "Beta Method": "connected",
        "Mentioned Dataset": "mentioned_only",
        "Unresolved Method": "unresolved",
        "Quarantined Method": "quarantined",
    }
    assert {node["label"] for node in result.bundle["graph"]["nodes"]} == {
        "Alpha Model", "Beta Method"
    }
