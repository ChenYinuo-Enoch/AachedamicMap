from __future__ import annotations

import copy
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from .profiles import EntityProfile
from .validation import atomic_json, read_json, surface_key


def _casefold_map(values: dict[str, str]) -> dict[str, str]:
    return {str(key).casefold(): str(value) for key, value in values.items() if key and value}


def canonical_name(value: Any, alias_map: dict[str, str]) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    return _casefold_map(alias_map).get(raw.casefold(), raw)


def replace_names(text: Any, alias_map: dict[str, str]) -> str:
    value = str(text or "")
    if not value or not alias_map:
        return value
    folded = _casefold_map(alias_map)
    variants = sorted(folded, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![A-Za-z0-9])(" + "|".join(re.escape(item) for item in variants) + r")(?![A-Za-z0-9])",
        flags=re.IGNORECASE,
    )
    return pattern.sub(lambda match: folded[match.group(1).casefold()], value)


def _relation_catalog(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    relations = payload.get("relation_types") or {}
    return relations if isinstance(relations, dict) else {}


def _type_lookup(
    profiles: list[EntityProfile], alias_map: dict[str, str]
) -> dict[str, str]:
    result: dict[str, str] = {}
    for profile in profiles:
        canonical = canonical_name(profile.name, alias_map)
        for name in profile.aliases | {profile.name, canonical}:
            result[surface_key(name)] = profile.entity_type
    return result


def _valid_domain_range(
    relation: str,
    source_type: str,
    target_type: str,
    catalog: dict[str, dict[str, Any]],
) -> bool:
    spec = catalog.get(relation)
    if not isinstance(spec, dict):
        return False
    domain = {str(item) for item in spec.get("domain") or []}
    range_types = {str(item) for item in spec.get("range") or []}
    return (not domain or source_type in domain) and (
        not range_types or target_type in range_types
    )


def build_canonical_progress(
    progress: dict[str, Any],
    *,
    profiles: list[EntityProfile],
    alias_map: dict[str, str],
    canonical_ids: dict[str, str],
    valid_paper_ids: set[str],
    relation_ontology_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    result = copy.deepcopy(progress)
    type_lookup = _type_lookup(profiles, alias_map)
    catalog = _relation_catalog(relation_ontology_path)

    for entry in (result.get("all_keywords") or {}).values():
        if not isinstance(entry, dict):
            continue
        keywords: list[str] = []
        seen: set[str] = set()
        for value in entry.get("keywords") or []:
            name = canonical_name(value, alias_map)
            key = name.casefold()
            if name and key not in seen:
                keywords.append(name)
                seen.add(key)
        ontology: dict[str, str] = {}
        for raw_name, entity_type in (entry.get("ontology") or {}).items():
            name = canonical_name(raw_name, alias_map)
            if name:
                ontology.setdefault(name, str(entity_type or "Entity"))
        entry["keywords"] = keywords
        entry["ontology"] = ontology
        entry["canonical_entity_ids"] = {
            name: canonical_ids[name]
            for name in keywords
            if name in canonical_ids
        }

    canonical_structured: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    warnings = defaultdict(int)
    for raw_item in progress.get("all_structured_relationships") or []:
        if not isinstance(raw_item, dict):
            continue
        item = copy.deepcopy(raw_item)
        original_source = str(item.get("source") or "").strip()
        original_target = str(item.get("target") or "").strip()
        source = canonical_name(original_source, alias_map)
        target = canonical_name(original_target, alias_map)
        relation = str(item.get("relation") or "").strip()
        paper_ids = item.get("paper_ids") or (
            [item.get("paper_id")] if item.get("paper_id") else []
        )
        paper_ids = sorted({str(value) for value in paper_ids if str(value or "").strip()})
        source_type = type_lookup.get(surface_key(source), "Entity")
        target_type = type_lookup.get(surface_key(target), "Entity")
        failures: list[str] = []
        if not source or not target or not relation:
            failures.append("missing_endpoint_or_relation_after_merge")
        if source.casefold() == target.casefold():
            failures.append("self_loop_after_merge")
        if valid_paper_ids and (not paper_ids or not set(paper_ids).issubset(valid_paper_ids)):
            failures.append("invalid_paper_ids_after_merge")
        if catalog and not _valid_domain_range(
            relation, source_type, target_type, catalog
        ):
            failures.append("domain_range_after_merge")
        if not str(item.get("evidence") or "").strip():
            warnings["missing_evidence"] += 1
        item.update(
            {
                "original_source": original_source,
                "original_target": original_target,
                "source": source,
                "target": target,
                "source_id": canonical_ids.get(source, ""),
                "target_id": canonical_ids.get(target, ""),
                "paper_ids": paper_ids,
            }
        )
        if failures:
            quarantined.append({**item, "failed_rules": failures})
            continue
        key = (source.casefold(), relation, target.casefold())
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = item
            continue
        existing["paper_ids"] = sorted(
            set(existing.get("paper_ids") or []) | set(paper_ids)
        )
        existing_evidence = existing.get("evidence")
        new_evidence = item.get("evidence")
        values = []
        for value in (existing_evidence, new_evidence):
            if isinstance(value, list):
                values.extend(str(entry) for entry in value if str(entry).strip())
            elif str(value or "").strip():
                values.append(str(value))
        if values:
            existing["evidence"] = list(dict.fromkeys(values))
    canonical_structured.extend(grouped[key] for key in sorted(grouped))

    result["all_structured_relationships"] = canonical_structured
    result["structured_relationships_authoritative"] = True
    result["all_relationships"] = [
        replace_names(line, alias_map)
        for line in progress.get("all_relationships") or []
    ]
    result["canonicalization_rejected_relationships"] = quarantined
    postcheck = {
        "input_relationship_count": len(progress.get("all_structured_relationships") or []),
        "canonical_relationship_count": len(canonical_structured),
        "quarantined_relationship_count": len(quarantined),
        "deduplicated_relationship_count": max(
            0,
            len(progress.get("all_structured_relationships") or [])
            - len(canonical_structured)
            - len(quarantined),
        ),
        "warning_counts": dict(sorted(warnings.items())),
        "quarantine_reasons": dict(
            sorted(
                defaultdict(
                    int,
                    {
                        reason: sum(reason in item.get("failed_rules", []) for item in quarantined)
                        for reason in {
                            reason
                            for item in quarantined
                            for reason in item.get("failed_rules", [])
                        }
                    },
                ).items()
            )
        ),
    }
    return result, postcheck


def write_legacy_compatible_outputs(
    run_dir: Path,
    progress: dict[str, Any],
    canonical_progress: dict[str, Any],
    alias_map: dict[str, str],
) -> None:
    atomic_json(run_dir / "synonym_map.json", alias_map)
    atomic_json(run_dir / "progress.canonicalized.json", canonical_progress)
    relationships = [
        replace_names(line, alias_map)
        for line in progress.get("all_relationships") or []
    ]
    (run_dir / "relationships.txt").write_text(
        "".join(f"{line}\n" for line in relationships), encoding="utf-8"
    )
    lines: list[str] = []
    for slot, entry in sorted(
        (canonical_progress.get("all_keywords") or {}).items(),
        key=lambda item: (
            (0, int(item[0]))
            if str(item[0]).isdigit()
            else (1, str(item[0]))
        ),
    ):
        lines.append(f"Paper {slot}: {entry.get('title', '')}")
        ontology = entry.get("ontology") or {}
        for keyword in entry.get("keywords") or []:
            entity_type = str(ontology.get(keyword) or "").strip()
            suffix = f" [{entity_type}]" if entity_type else ""
            lines.append(f"  {keyword}{suffix}")
        lines.append("")
    (run_dir / "keywords_global.txt").write_text("\n".join(lines), encoding="utf-8")


def enrich_bundle_with_registry(bundle_path: Path, canonical_ids_path: Path) -> None:
    if not bundle_path.is_file() or not canonical_ids_path.is_file():
        return
    bundle = read_json(bundle_path, {})
    ids = read_json(canonical_ids_path, {})
    if not isinstance(bundle, dict) or not isinstance(ids, dict):
        return
    for entity in bundle.get("entities") or []:
        name = str(entity.get("name") or "")
        entity["canonical_id"] = str(ids.get(name) or "")
    for relation in bundle.get("relationships") or []:
        relation["source_id"] = str(ids.get(str(relation.get("source") or "")) or "")
        relation["target_id"] = str(ids.get(str(relation.get("target") or "")) or "")
    graph = bundle.get("graph") or {}
    for node in graph.get("nodes") or []:
        name = str(node.get("id") or node.get("label") or "")
        node["canonical_id"] = str(ids.get(name) or "")
    for edge in graph.get("edges") or []:
        edge["source_id"] = str(ids.get(str(edge.get("from") or "")) or "")
        edge["target_id"] = str(ids.get(str(edge.get("to") or "")) or "")
    atomic_json(bundle_path, bundle)
