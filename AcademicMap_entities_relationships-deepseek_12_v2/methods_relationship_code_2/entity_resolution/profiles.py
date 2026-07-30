from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .validation import surface_key


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _sentences(value: Any) -> list[str]:
    text = _clean_text(value)
    if not text:
        return []
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?。！？])\s+|[\r\n]+", text)
        if part.strip()
    ]


def _clip(value: str, limit: int) -> str:
    text = _clean_text(value)
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 3)].rstrip() + "..."


def _taxonomy_labels(record: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    for key in ("top_theme", "research_field", "method_family", "method_design"):
        value = _clean_text(record.get(key))
        if value:
            labels.append(f"{key}:{value}")
    return labels


def _profile_key(name: str, entity_type: str) -> str:
    return hashlib.sha256(
        f"{entity_type}\0{surface_key(name)}".encode("utf-8")
    ).hexdigest()


@dataclass
class EntityProfile:
    key: str
    name: str
    entity_type: str
    aliases: set[str] = field(default_factory=set)
    paper_ids: set[str] = field(default_factory=set)
    contexts: list[str] = field(default_factory=list)
    taxonomy_counts: Counter[str] = field(default_factory=Counter)
    neighbors: Counter[str] = field(default_factory=Counter)
    mention_count: int = 0
    max_contexts: int = 3
    context_max_chars: int = 240
    max_neighbors: int = 5

    def taxonomy_labels(self) -> list[str]:
        return [
            label
            for label, _ in sorted(
                self.taxonomy_counts.items(), key=lambda item: (-item[1], item[0].casefold())
            )[:8]
        ]

    def neighbor_labels(self) -> list[str]:
        return [
            name
            for name, _ in sorted(
                self.neighbors.items(), key=lambda item: (-item[1], item[0].casefold())
            )[: self.max_neighbors]
        ]

    def selected_contexts(self) -> list[str]:
        return list(dict.fromkeys(self.contexts))[: self.max_contexts]

    def embedding_text(self) -> str:
        # The name is intentionally included exactly once. The separate name
        # channel still exists; this profile channel adds contextual meaning.
        taxonomy = ", ".join(self.taxonomy_labels())
        neighbors = ", ".join(self.neighbor_labels())
        contexts = " || ".join(self.selected_contexts())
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
            "contexts": self.selected_contexts(),
            "paper_classification_distribution": dict(
                sorted(self.taxonomy_counts.items())
            ),
            "relation_neighbors": self.neighbor_labels(),
            "mention_count": self.mention_count,
            "embedding_text": self.embedding_text(),
            "profile_sha256": self.profile_hash(),
        }


def _record_indexes(
    structured_records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_id: dict[str, dict[str, Any]] = {}
    by_title: dict[str, dict[str, Any]] = {}
    for record in structured_records:
        if not isinstance(record, dict):
            continue
        paper_id = _clean_text(record.get("paper_id"))
        title = _clean_text(record.get("title"))
        if paper_id:
            by_id[paper_id] = record
        if title:
            by_title[surface_key(title)] = record
    return by_id, by_title


def _context_candidates(
    name: str,
    record: dict[str, Any],
    fallback_title: str,
    context_max_chars: int,
) -> list[str]:
    title = _clean_text(record.get("title") or fallback_title)
    abstract = _clean_text(record.get("abstract") or record.get("summary"))
    pattern = re.compile(re.escape(name), flags=re.IGNORECASE)
    candidates: list[str] = []
    if title and pattern.search(title):
        candidates.append(title)
    candidates.extend(sentence for sentence in _sentences(abstract) if pattern.search(sentence))
    if not candidates and title:
        candidates.append(title)
    if not candidates and abstract:
        candidates.extend(_sentences(abstract)[:1])
    return [_clip(item, context_max_chars) for item in candidates if item]


def build_entity_profiles(
    progress: dict[str, Any],
    structured_records: list[dict[str, Any]],
    *,
    max_contexts: int = 3,
    context_max_chars: int = 240,
    max_neighbors: int = 5,
) -> list[EntityProfile]:
    records_by_id, records_by_title = _record_indexes(structured_records)
    profiles: dict[tuple[str, str], EntityProfile] = {}
    mention_lookup: dict[tuple[str, str], EntityProfile] = {}

    for slot, raw_entry in (progress.get("all_keywords") or {}).items():
        if not isinstance(raw_entry, dict):
            continue
        entry = raw_entry
        paper_id = _clean_text(
            entry.get("academic_paper_id") or entry.get("paper_id") or f"paper_{slot}"
        )
        title = _clean_text(entry.get("title"))
        record = records_by_id.get(paper_id) or records_by_title.get(surface_key(title)) or entry
        if not paper_id.startswith("paper_"):
            paper_id = _clean_text(record.get("paper_id") or paper_id)
        ontology = entry.get("ontology") or {}

        for raw_name in entry.get("keywords") or []:
            name = _clean_text(raw_name)
            if not name:
                continue
            entity_type = _clean_text(ontology.get(name))
            if not entity_type:
                entity_type = next(
                    (
                        _clean_text(value)
                        for key, value in ontology.items()
                        if surface_key(key) == surface_key(name)
                    ),
                    "Entity",
                ) or "Entity"
            group_key = (surface_key(name), entity_type)
            profile = profiles.get(group_key)
            if profile is None:
                profile = EntityProfile(
                    key=_profile_key(name, entity_type),
                    name=name,
                    entity_type=entity_type,
                    max_contexts=max_contexts,
                    context_max_chars=context_max_chars,
                    max_neighbors=max_neighbors,
                )
                profiles[group_key] = profile
            profile.aliases.add(name)
            profile.paper_ids.add(paper_id)
            profile.mention_count += 1
            profile.taxonomy_counts.update(_taxonomy_labels(record))
            for snippet in _context_candidates(name, record, title, context_max_chars):
                if snippet not in profile.contexts and len(profile.contexts) < max_contexts:
                    profile.contexts.append(snippet)
            mention_lookup[(paper_id, surface_key(name))] = profile

    for relation in progress.get("all_structured_relationships") or []:
        if not isinstance(relation, dict):
            continue
        paper_ids = relation.get("paper_ids") or (
            [relation.get("paper_id")] if relation.get("paper_id") else []
        )
        source = _clean_text(relation.get("source"))
        target = _clean_text(relation.get("target"))
        evidence = _clean_text(relation.get("evidence") or relation.get("statement"))
        for paper_id in sorted({_clean_text(value) for value in paper_ids if _clean_text(value)}):
            source_profile = mention_lookup.get((paper_id, surface_key(source)))
            target_profile = mention_lookup.get((paper_id, surface_key(target)))
            if source_profile and target:
                source_profile.neighbors[target] += 1
                if evidence and len(source_profile.contexts) < max_contexts:
                    source_profile.contexts.append(_clip(evidence, context_max_chars))
            if target_profile and source:
                target_profile.neighbors[source] += 1
                if evidence and len(target_profile.contexts) < max_contexts:
                    target_profile.contexts.append(_clip(evidence, context_max_chars))

    result = list(profiles.values())
    result.sort(key=lambda item: (item.entity_type, item.name.casefold(), item.key))
    return result


def profile_manifest(profiles: list[EntityProfile]) -> dict[str, Any]:
    by_type: dict[str, int] = defaultdict(int)
    for profile in profiles:
        by_type[profile.entity_type] += 1
    payload = [profile.as_dict() for profile in profiles]
    return {
        "profile_count": len(profiles),
        "by_type": dict(sorted(by_type.items())),
        "manifest_sha256": hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
