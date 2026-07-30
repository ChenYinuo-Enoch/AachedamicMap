from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .validation import surface_key


def _context_snippet(name: str, text: str, radius: int = 220) -> str:
    source = re.sub(r"\s+", " ", str(text or "")).strip()
    if not source:
        return ""
    match = re.search(re.escape(name), source, flags=re.IGNORECASE)
    if not match:
        return source[: radius * 2]
    start = max(0, match.start() - radius)
    end = min(len(source), match.end() + radius)
    return source[start:end].strip()


def _paper_text(record: dict[str, Any]) -> str:
    return " ".join(
        value
        for value in (
            str(record.get("title") or "").strip(),
            str(record.get("abstract") or record.get("summary") or "").strip(),
        )
        if value
    )


@dataclass
class EntityProfile:
    key: str
    name: str
    entity_type: str
    aliases: set[str] = field(default_factory=set)
    paper_ids: set[str] = field(default_factory=set)
    contexts: list[str] = field(default_factory=list)
    taxonomy_counts: Counter[str] = field(default_factory=Counter)
    neighbors: set[str] = field(default_factory=set)
    mention_count: int = 0

    def embedding_text(self) -> str:
        taxonomy = ", ".join(
            name for name, _ in self.taxonomy_counts.most_common(8) if name
        )
        contexts = " || ".join(dict.fromkeys(self.contexts[:6]))
        neighbors = ", ".join(sorted(self.neighbors, key=str.casefold)[:20])
        return (
            f"Name: {self.name}\n"
            f"Type: {self.entity_type}\n"
            f"Paper categories: {taxonomy}\n"
            f"Relation neighbors: {neighbors}\n"
            f"Contexts: {contexts}"
        )

    def profile_hash(self) -> str:
        return hashlib.sha256(self.embedding_text().encode("utf-8")).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "core_type": self.entity_type,
            "aliases": sorted(self.aliases, key=str.casefold),
            "paper_ids": sorted(self.paper_ids),
            "contexts": list(dict.fromkeys(self.contexts)),
            "paper_classification_distribution": dict(self.taxonomy_counts),
            "relation_neighbors": sorted(self.neighbors, key=str.casefold),
            "mention_count": self.mention_count,
            "profile_sha256": self.profile_hash(),
        }


def _taxonomy_labels(record: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in ("top_theme", "research_field", "method_family", "method_design"):
        value = str(record.get(key) or "").strip()
        if value:
            values.append(f"{key}:{value}")
    return values


def build_entity_profiles(
    progress: dict[str, Any],
    structured_records: list[dict[str, Any]],
) -> list[EntityProfile]:
    records_by_id = {
        str(record.get("paper_id")): record
        for record in structured_records
        if str(record.get("paper_id") or "").strip()
    }
    records_by_title = {
        surface_key(str(record.get("title") or "")): record
        for record in structured_records
        if str(record.get("title") or "").strip()
    }
    profiles: dict[tuple[str, str], EntityProfile] = {}
    mention_lookup: dict[tuple[str, str], EntityProfile] = {}

    for slot, entry in (progress.get("all_keywords") or {}).items():
        if not isinstance(entry, dict):
            continue
        paper_id = str(entry.get("academic_paper_id") or entry.get("paper_id") or "").strip()
        record = records_by_id.get(paper_id)
        if not record:
            record = records_by_title.get(surface_key(str(entry.get("title") or "")), {})
            paper_id = str(record.get("paper_id") or paper_id or f"paper_{slot}")
        ontology = entry.get("ontology") or {}
        paper_text = _paper_text(record or entry)
        for raw_name in entry.get("keywords") or []:
            name = str(raw_name or "").strip()
            if not name:
                continue
            entity_type = str(ontology.get(name) or "").strip()
            if not entity_type:
                entity_type = next(
                    (
                        str(value)
                        for key, value in ontology.items()
                        if surface_key(str(key)) == surface_key(name)
                    ),
                    "Entity",
                )
            group_key = (surface_key(name), entity_type)
            profile = profiles.get(group_key)
            if profile is None:
                profile_key = hashlib.sha256(
                    f"{entity_type}\0{surface_key(name)}".encode("utf-8")
                ).hexdigest()
                profile = EntityProfile(
                    key=profile_key,
                    name=name,
                    entity_type=entity_type,
                )
                profiles[group_key] = profile
            profile.aliases.add(name)
            profile.paper_ids.add(paper_id)
            profile.mention_count += 1
            snippet = _context_snippet(name, paper_text)
            if snippet and snippet not in profile.contexts and len(profile.contexts) < 12:
                profile.contexts.append(snippet)
            profile.taxonomy_counts.update(_taxonomy_labels(record))
            mention_lookup[(paper_id, surface_key(name))] = profile

    for relation in progress.get("all_structured_relationships") or []:
        if not isinstance(relation, dict):
            continue
        paper_ids = relation.get("paper_ids") or (
            [relation.get("paper_id")] if relation.get("paper_id") else []
        )
        source = str(relation.get("source") or "").strip()
        target = str(relation.get("target") or "").strip()
        for paper_id in {str(value) for value in paper_ids if str(value or "").strip()}:
            source_profile = mention_lookup.get((paper_id, surface_key(source)))
            target_profile = mention_lookup.get((paper_id, surface_key(target)))
            if source_profile and target:
                source_profile.neighbors.add(target)
            if target_profile and source:
                target_profile.neighbors.add(source)

    result = list(profiles.values())
    result.sort(key=lambda item: (item.entity_type, item.name.casefold(), item.key))
    return result


def profile_manifest(profiles: list[EntityProfile]) -> dict[str, Any]:
    by_type: dict[str, int] = defaultdict(int)
    for profile in profiles:
        by_type[profile.entity_type] += 1
    return {
        "profile_count": len(profiles),
        "by_type": dict(sorted(by_type.items())),
        "manifest_sha256": hashlib.sha256(
            json.dumps(
                [profile.as_dict() for profile in profiles],
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
    }
