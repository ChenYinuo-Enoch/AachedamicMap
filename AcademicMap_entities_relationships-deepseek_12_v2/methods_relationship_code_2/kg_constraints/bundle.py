from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .canonicalization import CanonicalizationResult
from .community import CommunityResult
from .profiles import EntityProfile
from .registry import RegistryResult
from .schema import SchemaCatalog, canonical_relation_key
from .validation import surface_key


TYPE_COLORS = {
    "Model": "#0b6e4f",
    "Method": "#d17b0f",
    "Task": "#355070",
    "Object": "#6d597a",
    "Performance_Qualitative": "#b24c63",
    "Performance_Quantitative": "#1f8a70",
    "Entity": "#64748b",
}


@dataclass
class ConstraintBundleResult:
    bundle: dict[str, Any]
    post_merge_quarantine: list[dict[str, Any]]


def _profile_lookup(profiles: list[EntityProfile]) -> dict[tuple[str, str], str]:
    return {
        (surface_key(profile.name), profile.entity_type): profile.key
        for profile in profiles
    }


def _relationship_id(source_id: str, relation: str, target_id: str) -> str:
    digest = hashlib.sha256(
        f"{source_id}\0{relation}\0{target_id}".encode("utf-8")
    ).hexdigest()[:24]
    return f"rel:{digest}"


def _paper_id(slot: str, entry: dict[str, Any]) -> str:
    value = str(entry.get("academic_paper_id") or entry.get("paper_id") or "").strip()
    if value:
        return value
    return f"paper_{int(slot):03d}" if slot.isdigit() else f"paper_{slot}"


def _valid_evidence_locations(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    for item in value:
        if not isinstance(item, dict):
            return False
        if str(item.get("field") or "") not in {"title", "abstract"}:
            return False
        try:
            start = int(item.get("start_char"))
            end = int(item.get("end_char"))
            sentence_index = int(item.get("sentence_index"))
        except (TypeError, ValueError):
            return False
        if start < 0 or end <= start or sentence_index < 0:
            return False
        if not str(item.get("text") or "").strip():
            return False
    return True


def _valid_evidence_span(value: Any) -> bool:
    if not isinstance(value, dict) or value.get("exact_match") is not True:
        return False
    if str(value.get("evidence_source") or "") != "title_or_abstract":
        return False
    for key in ("source_mention", "relation_trigger", "target_mention"):
        item = value.get(key)
        if not isinstance(item, dict) or not str(item.get("text") or ""):
            return False
        try:
            start, end = int(item.get("start")), int(item.get("end"))
        except (TypeError, ValueError):
            return False
        if start < 0 or end <= start:
            return False
    return bool(str(value.get("sentence_text") or ""))


def build_constraint_bundle(
    progress: dict[str, Any],
    profiles: list[EntityProfile],
    canonicalization: CanonicalizationResult,
    registry: RegistryResult,
    communities: CommunityResult,
    *,
    validation_quarantine: list[dict[str, Any]],
    schema_version: str,
    algorithm_version: str,
    schema: SchemaCatalog | None = None,
    valid_paper_ids: set[str] | None = None,
    require_evidence_locations: bool = True,
) -> ConstraintBundleResult:
    profile_lookup = _profile_lookup(profiles)
    profiles_by_key = {profile.key: profile for profile in profiles}

    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    post_quarantine: list[dict[str, Any]] = []
    for raw in progress.get("all_structured_relationships") or []:
        if not isinstance(raw, dict):
            continue
        source_type = str(raw.get("source_type") or "")
        target_type = str(raw.get("target_type") or "")
        source_profile = profile_lookup.get(
            (surface_key(str(raw.get("source") or "")), source_type)
        )
        target_profile = profile_lookup.get(
            (surface_key(str(raw.get("target") or "")), target_type)
        )
        if not source_profile or not target_profile:
            post_quarantine.append(
                {
                    "reason": "profile_lookup_failed",
                    "source": raw.get("source"),
                    "relation": raw.get("relation"),
                    "target": raw.get("target"),
                    "paper_ids": raw.get("paper_ids") or [],
                    "original": raw,
                }
            )
            continue
        source_id = registry.profile_to_id[source_profile]
        target_id = registry.profile_to_id[target_profile]
        source_name = registry.profile_to_name[source_profile]
        target_name = registry.profile_to_name[target_profile]
        relation = canonical_relation_key(
            str(raw.get("canonical_relation") or raw.get("relation") or "")
        )
        paper_ids = {
            str(value)
            for value in (
                raw.get("paper_ids")
                or ([raw.get("paper_id")] if raw.get("paper_id") else [])
            )
            if str(value or "").strip()
        }
        failed_rules: list[str] = []
        if schema is not None:
            if not schema.relation_allowed(relation):
                failed_rules.append("unknown_relation_after_canonicalization")
            elif not schema.domain_range_valid(relation, source_type, target_type):
                failed_rules.append("domain_range_invalid_after_canonicalization")
        if valid_paper_ids is not None:
            if not paper_ids:
                failed_rules.append("missing_paper_ids_after_canonicalization")
            elif not paper_ids <= valid_paper_ids:
                failed_rules.append("unknown_paper_ids_after_canonicalization")
            if require_evidence_locations and not _valid_evidence_locations(
                raw.get("evidence_locations")
            ):
                failed_rules.append("invalid_evidence_locations_after_canonicalization")
            if require_evidence_locations and not _valid_evidence_span(
                raw.get("evidence_span")
            ):
                failed_rules.append("invalid_evidence_span_after_canonicalization")
        if failed_rules:
            post_quarantine.append(
                {
                    "reason": "post_merge_validation_failed",
                    "failed_rules": failed_rules,
                    "source": source_name,
                    "source_id": source_id,
                    "relation": relation,
                    "target": target_name,
                    "target_id": target_id,
                    "paper_ids": sorted(paper_ids),
                    "original": raw,
                }
            )
            continue
        if source_id == target_id:
            post_quarantine.append(
                {
                    "reason": "self_loop_after_canonicalization",
                    "source": source_name,
                    "source_id": source_id,
                    "relation": relation,
                    "target": target_name,
                    "target_id": target_id,
                    "paper_ids": raw.get("paper_ids") or [],
                    "original": raw,
                }
            )
            continue
        key = (source_id, relation, target_id)
        item = grouped.setdefault(
            key,
            {
                "id": _relationship_id(source_id, relation, target_id),
                "source": source_name,
                "source_id": source_id,
                "target": target_name,
                "target_id": target_id,
                "relation": relation,
                "canonical_relation": relation,
                "relation_label": relation.replace("_", " "),
                "source_type": source_type,
                "target_type": target_type,
                "original_relations": set(),
                "mapping_reasons": set(),
                "statements": set(),
                "evidence": set(),
                "evidence_records": [],
                "paper_ids": set(),
                "confidence_values": [],
                "count": 0,
            },
        )
        original_relation = str(raw.get("original_relation") or raw.get("relation") or "").strip()
        if original_relation:
            item["original_relations"].add(original_relation)
        reason = str(raw.get("relation_mapping_reason") or "").strip()
        if reason:
            item["mapping_reasons"].add(reason)
        statement = str(raw.get("statement") or "").strip()
        if statement:
            item["statements"].add(statement)
        evidence = raw.get("evidence")
        if isinstance(evidence, list):
            item["evidence"].update(str(value).strip() for value in evidence if str(value).strip())
        elif str(evidence or "").strip():
            item["evidence"].add(str(evidence).strip())
        item["evidence_records"].append(
            {
                "paper_ids": sorted(paper_ids),
                "submitted_evidence": raw.get("submitted_evidence", raw.get("evidence")),
                "evidence_text": raw.get("evidence_text", raw.get("evidence")),
                "evidence_locations": list(raw.get("evidence_locations") or []),
                "evidence_span": raw.get("evidence_span"),
                "evidence_status": str(raw.get("evidence_status") or "legacy_unverified"),
                "statement": raw.get("statement"),
                "original_relation": raw.get("original_relation", raw.get("relation")),
            }
        )
        item["paper_ids"].update(paper_ids)
        try:
            if raw.get("confidence") is not None:
                item["confidence_values"].append(float(raw["confidence"]))
        except (TypeError, ValueError):
            pass
        item["count"] += 1

    relationships: list[dict[str, Any]] = []
    degree: Counter[str] = Counter()
    for item in grouped.values():
        original_relations = sorted(item.pop("original_relations"), key=str.casefold)
        mapping_reasons = sorted(item.pop("mapping_reasons"))
        item["original_relation"] = original_relations[0] if original_relations else item["relation"]
        item["original_relations"] = original_relations
        item["mapping_reason"] = mapping_reasons[0] if len(mapping_reasons) == 1 else mapping_reasons
        item["statements"] = sorted(item["statements"])
        item["evidence"] = sorted(item["evidence"])
        item["paper_ids"] = sorted(item["paper_ids"])
        confidence_values = item.pop("confidence_values")
        if confidence_values:
            item["confidence"] = round(sum(confidence_values) / len(confidence_values), 4)
        relationships.append(item)
        degree[item["source_id"]] += 1
        degree[item["target_id"]] += 1
    relationships.sort(
        key=lambda item: (item["source"].casefold(), item["relation"], item["target"].casefold())
    )

    review_profile_keys: set[str] = set()
    for review in canonicalization.review_queue:
        if not isinstance(review, dict):
            continue
        review_profile_keys.update(
            str(value)
            for key in ("member_keys",)
            for value in review.get(key) or []
            if str(value)
        )
        for key in (
            "left_profile_key", "right_profile_key", "member_profile_key",
            "canonical_profile_key",
        ):
            if str(review.get(key) or ""):
                review_profile_keys.add(str(review[key]))
    review_entity_ids = {
        registry.profile_to_id[key]
        for key in review_profile_keys
        if key in registry.profile_to_id
    }
    quarantine_surfaces = {
        surface_key(str(item.get(key) or ""))
        for item in list(validation_quarantine) + list(post_quarantine)
        if isinstance(item, dict)
        for key in ("source", "target")
        if str(item.get(key) or "").strip()
    }

    decision_sources_by_entity: dict[str, set[str]] = defaultdict(set)
    for decision in canonicalization.decisions:
        if not isinstance(decision, dict):
            continue
        source = str(decision.get("decision_source") or decision.get("source") or "").strip()
        if not source:
            continue
        for key in ("left_profile_key", "right_profile_key"):
            profile_key = str(decision.get(key) or "")
            entity_id = registry.profile_to_id.get(profile_key)
            if entity_id:
                decision_sources_by_entity[entity_id].add(source)

    entities: list[dict[str, Any]] = []
    for registered in registry.entities:
        item = registered.as_dict()
        item["relation_count"] = int(degree[registered.canonical_id])
        if surface_key(registered.canonical_name) in quarantine_surfaces:
            item["entity_state"] = "quarantined"
        elif registered.canonical_id in review_entity_ids:
            item["entity_state"] = "unresolved"
        elif item["relation_count"] > 0:
            item["entity_state"] = "connected"
        else:
            item["entity_state"] = "mentioned_only"
        item["resolution_decision_sources"] = sorted(
            decision_sources_by_entity.get(registered.canonical_id, set())
        )
        community_id = communities.membership.get(registered.canonical_id, "")
        if community_id:
            item["community_id"] = community_id
        entities.append(item)

    papers: list[dict[str, Any]] = []
    for slot, entry in (progress.get("all_keywords") or {}).items():
        if not isinstance(entry, dict):
            continue
        ontology = entry.get("ontology") or {}
        keywords: set[str] = set()
        canonical_ontology: dict[str, str] = {}
        for raw_name in entry.get("keywords") or []:
            name = str(raw_name or "").strip()
            entity_type = str(ontology.get(name) or "")
            profile_key = profile_lookup.get((surface_key(name), entity_type))
            canonical_name = registry.profile_to_name.get(profile_key or "", name)
            if canonical_name:
                keywords.add(canonical_name)
                canonical_ontology[canonical_name] = entity_type
        paper_id = _paper_id(str(slot), entry)
        focal = entry.get("focal_method_resolution") or {}
        focal_profile_key = profile_lookup.get(
            (
                surface_key(str(focal.get("focal_method_name") or "")),
                str(focal.get("focal_method_type") or ""),
            )
        )
        focal_entity_id = registry.profile_to_id.get(focal_profile_key or "", "")
        focal_coreferences = []
        for raw_coreference in focal.get("coreferences") or []:
            if not isinstance(raw_coreference, dict) or not focal_entity_id:
                continue
            focal_coreferences.append(
                {**raw_coreference, "resolved_entity_id": focal_entity_id}
            )
        papers.append(
            {
                "paper_id": paper_id,
                "academic_paper_id": str(entry.get("academic_paper_id") or ""),
                "entity_paper_id": f"paper_{int(slot):03d}" if str(slot).isdigit() else f"paper_{slot}",
                "slot": int(slot) if str(slot).isdigit() else slot,
                "source_paper_index": entry.get("source_paper_index") or slot,
                "source_order": entry.get("source_order"),
                "run_index": entry.get("run_index"),
                "title": entry.get("title", ""),
                "focal_method_entity_id": focal_entity_id or None,
                "focal_method_coreferences": focal_coreferences,
                "keywords": sorted(keywords, key=str.casefold),
                "ontology": canonical_ontology,
            }
        )
    papers.sort(key=lambda item: str(item["paper_id"]))

    entity_by_id = {entity["id"]: entity for entity in entities}
    connected = {
        relation["source_id"] for relation in relationships
    } | {relation["target_id"] for relation in relationships}
    graph = {
        "nodes": [
            {
                "id": entity["name"],
                "canonical_id": entity["id"],
                "label": entity["name"],
                "group": entity["type"],
                "color": TYPE_COLORS.get(entity["type"], TYPE_COLORS["Entity"]),
                "value": 12 + min(int(entity.get("relation_count") or 0), 18),
                "meta": entity,
            }
            for entity in entities
            if entity["id"] in connected and entity.get("entity_state") == "connected"
        ],
        "edges": [
            {
                "id": relation["id"],
                "from": relation["source"],
                "to": relation["target"],
                "from_id": relation["source_id"],
                "to_id": relation["target_id"],
                "label": relation["relation_label"],
                "title": relation["relation_label"],
                "width": 1.5 + min(int(relation.get("count") or 1), 5),
                "meta": relation,
            }
            for relation in relationships
        ],
    }
    rejected = list(validation_quarantine) + post_quarantine
    orphan_count = sum(int(entity.get("relation_count") or 0) == 0 for entity in entities)
    quality = {
        "relationship_count": len(relationships),
        "rejected_relationship_count": len(rejected),
        "relations_without_paper_id": sum(
            not relation.get("paper_ids") for relation in relationships
        ),
        "relations_without_verified_evidence_span": sum(
            not all(
                record.get("evidence_status") == "verified"
                and _valid_evidence_span(record.get("evidence_span"))
                for record in relation.get("evidence_records") or []
            )
            for relation in relationships
        ),
        "self_loop_count": sum(
            relation["source_id"] == relation["target_id"] for relation in relationships
        ),
        "orphan_entity_count": orphan_count,
        "entity_state_counts": dict(
            Counter(str(entity.get("entity_state") or "unresolved") for entity in entities)
        ),
        "hidden_orphan_entities_in_graph": orphan_count,
        "stable_endpoint_id_count": sum(
            bool(relation.get("source_id") and relation.get("target_id"))
            for relation in relationships
        ),
    }
    bundle = {
        "meta": {
            "built_at": datetime.now().isoformat(timespec="seconds"),
            "paper_count": len(papers),
            "entity_count": len(entities),
            "relationship_count": len(relationships),
            "rejected_relationship_count": len(rejected),
            "format": "methods_relationship_constrained_bundle_v1",
            "schema_version": schema_version,
            "algorithm_version": algorithm_version,
            "quality_report": quality,
        },
        "papers": papers,
        "entities": entities,
        "relationships": relationships,
        "relations": relationships,
        "graph": graph,
        "synonym_map": dict(sorted(canonicalization.alias_map.items(), key=lambda item: item[0].casefold())),
        "quality_report": quality,
        "communities": communities.as_dict(),
        "community_reports": {},
        "unparsed_relationships": [],
        "rejected_relationships": rejected,
    }
    return ConstraintBundleResult(bundle=bundle, post_merge_quarantine=post_quarantine)
