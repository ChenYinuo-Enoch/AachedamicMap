from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


METHODS_DIR = Path(__file__).resolve().parents[1]
CORE_ENTITIES_PATH = METHODS_DIR / "ontology_entities.yaml"
CORE_RELATIONS_PATH = METHODS_DIR / "ontology_relations.yaml"

RELATION_SURFACE_ALIASES = {
    "use": "uses",
    "uses": "uses",
    "utilize": "uses",
    "utilizes": "uses",
    "employ": "uses",
    "employs": "uses",
    "leverage": "uses",
    "leverages": "uses",
    "contain": "incorporates",
    "contains": "incorporates",
    "include": "incorporates",
    "includes": "incorporates",
    "integrate": "incorporates",
    "integrates": "incorporates",
    "based on": "builds_upon",
    "builds on": "builds_upon",
    "builds upon": "builds_upon",
    "solve": "addresses",
    "solves": "addresses",
    "tackle": "addresses",
    "tackles": "addresses",
    "operate on": "acts_on",
    "operates on": "acts_on",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Schema file must be a mapping: {path}")
    return payload


def canonical_relation_key(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    normalized = re.sub(r"\s+", " ", raw.replace("-", " ").replace("_", " ")).strip()
    lowered = normalized.casefold()
    if lowered in RELATION_SURFACE_ALIASES:
        return RELATION_SURFACE_ALIASES[lowered]
    return lowered.replace(" ", "_")


@dataclass(frozen=True)
class SchemaCatalog:
    entity_types: dict[str, dict[str, Any]]
    relation_types: dict[str, dict[str, Any]]
    entity_subtypes: dict[str, dict[str, Any]]
    core_entity_types: frozenset[str]
    core_relation_types: frozenset[str]
    version: str

    def relation(self, value: str) -> dict[str, Any] | None:
        return self.relation_types.get(canonical_relation_key(value))

    def relation_allowed(self, value: str) -> bool:
        return canonical_relation_key(value) in self.relation_types

    def valid_entity_type(self, value: str) -> bool:
        return str(value or "") in self.entity_types

    def domain_range_valid(
        self,
        relation: str,
        source_type: str,
        target_type: str,
    ) -> bool:
        spec = self.relation(relation)
        if not spec:
            return False
        domains = {str(value) for value in (spec.get("domain") or [])}
        ranges = {str(value) for value in (spec.get("range") or [])}
        return source_type in domains and target_type in ranges

    def compatible_relations(self, source_type: str, target_type: str) -> list[str]:
        return sorted(
            relation
            for relation in self.relation_types
            if self.domain_range_valid(relation, source_type, target_type)
        )


def load_schema_catalog(approved_schema_path: str | Path) -> SchemaCatalog:
    entities_doc = _load_yaml(CORE_ENTITIES_PATH)
    relations_doc = _load_yaml(CORE_RELATIONS_PATH)
    approved_path = Path(approved_schema_path).expanduser().resolve()
    approved_doc = _load_yaml(approved_path)

    core_entities = dict(entities_doc.get("entity_types") or {})
    core_relations = dict(relations_doc.get("relation_types") or {})
    approved_relations = dict(approved_doc.get("relation_types") or {})
    approved_subtypes = dict(approved_doc.get("entity_subtypes") or {})

    for relation, spec in approved_relations.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Approved relation {relation!r} must be a mapping")
        domains = {str(value) for value in (spec.get("domain") or [])}
        ranges = {str(value) for value in (spec.get("range") or [])}
        unknown = (domains | ranges) - set(core_entities)
        if unknown:
            raise ValueError(
                f"Approved relation {relation!r} uses unknown entity types: {sorted(unknown)}"
            )

    for subtype, spec in approved_subtypes.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Approved subtype {subtype!r} must be a mapping")
        parent = str(spec.get("parent") or "")
        if parent not in core_entities:
            raise ValueError(f"Approved subtype {subtype!r} has unknown parent: {parent!r}")

    relation_types = dict(core_relations)
    for raw_name, spec in approved_relations.items():
        key = canonical_relation_key(raw_name)
        if key in relation_types:
            raise ValueError(f"Approved relation duplicates a core relation: {raw_name!r}")
        relation_types[key] = dict(spec)

    digest_payload = {
        "core_entities_sha256": hashlib.sha256(CORE_ENTITIES_PATH.read_bytes()).hexdigest(),
        "core_relations_sha256": hashlib.sha256(CORE_RELATIONS_PATH.read_bytes()).hexdigest(),
        "approved_sha256": hashlib.sha256(approved_path.read_bytes()).hexdigest(),
        "approved_relations": sorted(relation_types),
        "approved_subtypes": sorted(approved_subtypes),
    }
    version = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return SchemaCatalog(
        entity_types=core_entities,
        relation_types=relation_types,
        entity_subtypes=approved_subtypes,
        core_entity_types=frozenset(core_entities),
        core_relation_types=frozenset(core_relations),
        version=version,
    )
