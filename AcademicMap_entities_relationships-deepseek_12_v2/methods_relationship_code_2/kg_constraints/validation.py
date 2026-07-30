from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from entity_resolution.focal_method import resolve_focal_method_coreferences

from .schema import SchemaCatalog, canonical_relation_key


def normalized_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(character for character in text if character.isalnum())


def surface_key(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = re.sub(r"[\W_]+", "", text, flags=re.UNICODE)
    return text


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


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _relation_paper_ids(raw: dict[str, Any]) -> list[str]:
    values = raw.get("paper_ids")
    if not isinstance(values, list):
        values = [raw.get("paper_id")] if raw.get("paper_id") else []
    return sorted({str(value).strip() for value in values if str(value or "").strip()})


def _evidence_parts(raw: dict[str, Any]) -> list[str]:
    evidence = raw.get("evidence")
    if isinstance(evidence, list):
        return [
            str(value or "").strip()
            for value in evidence
            if str(value or "").strip()
        ]
    value = str(evidence or "").strip()
    return [value] if value else []


def _normalized_with_offsets(value: str) -> tuple[str, list[int]]:
    normalized: list[str] = []
    offsets: list[int] = []
    for index, character in enumerate(str(value or "")):
        expanded = unicodedata.normalize("NFKC", character).casefold()
        for item in expanded:
            if item.isalnum():
                normalized.append(item)
                offsets.append(index)
    return "".join(normalized), offsets


def _sentence_index(text: str, position: int) -> int:
    if position <= 0:
        return 0
    boundaries = list(re.finditer(r"(?:[.!?。！？]\s+|\n+)", text[:position]))
    return len(boundaries)


def _locate_evidence_part(
    record: dict[str, Any], evidence: str
) -> tuple[dict[str, Any] | None, str]:
    needle = normalized_text(evidence)
    if not needle:
        return None, ""
    fields = (
        ("title", str(record.get("title") or "")),
        ("abstract", str(record.get("abstract") or record.get("summary") or "")),
    )
    for field, source in fields:
        normalized_source, offsets = _normalized_with_offsets(source)
        start_normalized = normalized_source.find(needle)
        if start_normalized < 0 or not offsets:
            continue
        end_normalized = start_normalized + len(needle) - 1
        if end_normalized >= len(offsets):
            continue
        start_char = offsets[start_normalized]
        end_char = offsets[end_normalized] + 1
        exact_text = source[start_char:end_char]
        return (
            {
                "field": field,
                "sentence_index": _sentence_index(source, start_char),
                "start_char": start_char,
                "end_char": end_char,
                "text": exact_text,
            },
            exact_text,
        )
    return None, ""


def _sentence_bounds(text: str, position: int) -> tuple[int, int]:
    start = 0
    for match in re.finditer(r"(?:[.!?。！？]\s+|\n+)", text):
        if match.end() > position:
            return start, match.start() + 1
        start = match.end()
    return start, len(text)


def _locate_unique_literal(
    record: dict[str, Any], value: str, *, preferred_field: str = ""
) -> tuple[dict[str, Any] | None, str]:
    needle = str(value or "").strip()
    if not needle:
        return None, "missing_text"
    matches: list[dict[str, Any]] = []
    for field, document in (
        ("title", str(record.get("title") or "")),
        ("abstract", str(record.get("abstract") or record.get("summary") or "")),
    ):
        if preferred_field and field != preferred_field:
            continue
        for match in re.finditer(re.escape(needle), document, flags=re.IGNORECASE):
            matches.append(
                {
                    "field": field,
                    "start": match.start(),
                    "end": match.end(),
                    "text": document[match.start():match.end()],
                    "document": document,
                }
            )
    if len(matches) != 1:
        return None, "ambiguous_text" if matches else "text_not_found"
    return matches[0], ""


def build_exact_evidence_span(
    record: dict[str, Any], *, source: str, relation: str, target: str,
    preferred_field: str = "",
) -> tuple[dict[str, Any] | None, str]:
    source_span, source_error = _locate_unique_literal(record, source, preferred_field=preferred_field)
    target_span, target_error = _locate_unique_literal(record, target, preferred_field=preferred_field)
    if source_span is None or target_span is None:
        return None, source_error or target_error
    if source_span["field"] != target_span["field"]:
        return None, "mentions_in_different_fields"
    document = str(source_span["document"])
    source_bounds = _sentence_bounds(document, int(source_span["start"]))
    target_bounds = _sentence_bounds(document, int(target_span["start"]))
    if source_bounds != target_bounds:
        return None, "mentions_in_different_sentences"
    sentence_start, sentence_end = source_bounds
    relation_span = None
    relation_text = str(relation or "").replace("_", " ").strip()
    if relation_text:
        candidates = list(
            re.finditer(
                re.escape(relation_text),
                document[sentence_start:sentence_end],
                flags=re.IGNORECASE,
            )
        )
        if len(candidates) == 1:
            match = candidates[0]
            relation_span = {
                "start": sentence_start + match.start(),
                "end": sentence_start + match.end(),
                "text": document[sentence_start + match.start():sentence_start + match.end()],
            }
    if relation_span is None:
        between_start = min(int(source_span["end"]), int(target_span["end"]))
        between_end = max(int(source_span["start"]), int(target_span["start"]))
        raw_between = document[between_start:between_end]
        leading = len(raw_between) - len(raw_between.lstrip(" \t,;:()[]{}-"))
        trailing = len(raw_between.rstrip(" \t,;:()[]{}-"))
        trigger_text = raw_between[leading:trailing]
        if trigger_text and len(trigger_text) <= 80:
            relation_span = {
                "start": between_start + leading,
                "end": between_start + trailing,
                "text": trigger_text,
            }
    if relation_span is None:
        return None, "relation_trigger_not_found"
    sentence_text = document[sentence_start:sentence_end]
    for item in (source_span, relation_span, target_span):
        if document[int(item["start"]):int(item["end"])] != item["text"]:
            return None, "character_span_mismatch"
    return {
        "source_mention": {key: source_span[key] for key in ("text", "start", "end")},
        "relation_trigger": relation_span,
        "target_mention": {key: target_span[key] for key in ("text", "start", "end")},
        "sentence_id": _sentence_index(document, sentence_start),
        "sentence_text": sentence_text,
        "evidence_source": "title_or_abstract",
        "document_field": source_span["field"],
        "exact_match": True,
        "index_convention": "python_start_inclusive_end_exclusive",
    }, ""


def locate_evidence_parts(
    record: dict[str, Any], evidence_parts: list[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    locations: list[dict[str, Any]] = []
    exact_parts: list[str] = []
    for part in evidence_parts:
        location, exact_text = _locate_evidence_part(record, part)
        if location is None:
            return [], []
        locations.append(location)
        exact_parts.append(exact_text)
    return locations, exact_parts


def _progress_entries(progress: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    entries: list[tuple[str, dict[str, Any]]] = []
    for slot, value in (progress.get("all_keywords") or {}).items():
        if isinstance(value, dict):
            entries.append((str(slot), value))
    return entries


def _paper_entity_index(
    progress: dict[str, Any],
) -> tuple[dict[str, dict[str, tuple[str, str]]], dict[str, str]]:
    by_paper: dict[str, dict[str, tuple[str, str]]] = {}
    title_by_paper: dict[str, str] = {}
    for slot, entry in _progress_entries(progress):
        paper_id = str(entry.get("academic_paper_id") or entry.get("paper_id") or "").strip()
        if not paper_id:
            paper_id = f"paper_{int(slot):03d}" if slot.isdigit() else f"paper_{slot}"
        ontology = entry.get("ontology") or {}
        index: dict[str, tuple[str, str]] = {}
        for keyword in entry.get("keywords") or []:
            name = str(keyword or "").strip()
            if not name:
                continue
            entity_type = str(ontology.get(name) or "").strip()
            if not entity_type:
                matched = next(
                    (
                        str(value)
                        for key, value in ontology.items()
                        if surface_key(str(key)) == surface_key(name)
                    ),
                    "",
                )
                entity_type = matched
            index[surface_key(name)] = (name, entity_type)
        for raw_name, raw_type in ontology.items():
            name = str(raw_name or "").strip()
            if name:
                index.setdefault(surface_key(name), (name, str(raw_type or "").strip()))
        by_paper[paper_id] = index
        title_by_paper[paper_id] = str(entry.get("title") or "")
    return by_paper, title_by_paper


@dataclass
class ValidationResult:
    raw_merged_progress: dict[str, Any]
    merged_progress: dict[str, Any]
    quarantine: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    theme_outputs: dict[str, str]
    rule_counts: dict[str, int]
    source_relation_count: int
    accepted_relation_count: int

    def report(self) -> dict[str, Any]:
        return {
            "source_relation_count": self.source_relation_count,
            "accepted_relation_count": self.accepted_relation_count,
            "quarantined_relation_count": len(self.quarantine),
            "warning_count": len(self.warnings),
            "rule_counts": dict(self.rule_counts),
            "theme_outputs": dict(self.theme_outputs),
        }


def merge_raw_run_progress(run_root: Path) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "completed_indices": [],
        "all_keywords": {},
        "all_relationships": [],
        "all_structured_relationships": [],
        "rejected_relationships": [],
    }
    theme_dirs = sorted(
        (
            path
            for path in run_root.iterdir()
            if path.is_dir() and (path / "theme_meta.json").is_file()
        ),
        key=lambda path: path.name,
    )
    for theme_dir in theme_dirs:
        progress_path = theme_dir / "methods_run" / "progress.json"
        if not progress_path.is_file():
            raise FileNotFoundError(f"Missing raw theme progress: {progress_path}")
        progress = _read_json(progress_path)
        for _, entry in _progress_entries(progress):
            slot = len(merged["completed_indices"]) + 1
            merged["completed_indices"].append(slot)
            merged["all_keywords"][str(slot)] = copy.deepcopy(entry)
        merged["all_relationships"].extend(
            copy.deepcopy(progress.get("all_relationships") or [])
        )
        merged["all_structured_relationships"].extend(
            copy.deepcopy(progress.get("all_structured_relationships") or [])
        )
        merged["rejected_relationships"].extend(
            copy.deepcopy(progress.get("rejected_relationships") or [])
        )
    return merged


def _entry_paper_id(entry: dict[str, Any]) -> str:
    return str(
        entry.get("academic_paper_id")
        or entry.get("paper_id")
        or ""
    ).strip()


def _relation_paper_id_set(relation: dict[str, Any]) -> set[str]:
    values = relation.get("paper_ids") or (
        [relation.get("paper_id")] if relation.get("paper_id") else []
    )
    return {str(value).strip() for value in values if str(value).strip()}


def filter_progress_by_paper_ids(
    progress: dict[str, Any], paper_ids: set[str]
) -> dict[str, Any]:
    """Return a slot-independent progress subset for the requested academic IDs."""
    wanted = {str(value).strip() for value in paper_ids if str(value).strip()}
    selected_entries = [
        copy.deepcopy(entry)
        for _, entry in _progress_entries(progress)
        if _entry_paper_id(entry) in wanted
    ]
    structured = [
        copy.deepcopy(relation)
        for relation in progress.get("all_structured_relationships") or []
        if _relation_paper_id_set(relation) & wanted
    ]
    rejected = [
        copy.deepcopy(relation)
        for relation in progress.get("rejected_relationships") or []
        if isinstance(relation, dict) and _relation_paper_id_set(relation) & wanted
    ]
    quarantined = [
        copy.deepcopy(relation)
        for relation in progress.get("quarantined_relationships") or []
        if isinstance(relation, dict) and _relation_paper_id_set(relation) & wanted
    ]
    statements = [
        str(relation.get("statement") or "").strip()
        for relation in structured
        if str(relation.get("statement") or "").strip()
    ]
    return {
        "completed_indices": list(range(1, len(selected_entries) + 1)),
        "all_keywords": {
            str(index): entry for index, entry in enumerate(selected_entries, start=1)
        },
        "all_relationships": statements,
        "all_structured_relationships": structured,
        "rejected_relationships": rejected,
        "quarantined_relationships": quarantined,
    }


def _relation_merge_key(relation: Any) -> str:
    if not isinstance(relation, dict):
        return json.dumps(relation, ensure_ascii=False, sort_keys=True, default=str)
    payload = {
        "paper_ids": sorted(_relation_paper_id_set(relation)),
        "source": surface_key(str(relation.get("source") or "")),
        "relation": canonical_relation_key(
            str(
                relation.get("canonical_relation")
                or relation.get("relation")
                or relation.get("original_relation")
                or ""
            )
        ),
        "target": surface_key(str(relation.get("target") or "")),
        "submitted_evidence": relation.get("submitted_evidence", relation.get("evidence")),
        "evidence_locations": relation.get("evidence_locations") or [],
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def _merge_unique_items(
    base_items: list[Any], delta_items: list[Any], *, key_fn
) -> list[Any]:
    merged: list[Any] = []
    positions: dict[str, int] = {}
    for item in list(base_items or []) + list(delta_items or []):
        key = key_fn(item)
        copied = copy.deepcopy(item)
        if key in positions:
            merged[positions[key]] = copied
        else:
            positions[key] = len(merged)
            merged.append(copied)
    return merged


def merge_progress_payloads(
    base: dict[str, Any], delta: dict[str, Any]
) -> dict[str, Any]:
    """Append or replace papers by stable paper_id without relying on slot numbers."""
    entries: list[dict[str, Any]] = []
    positions: dict[str, int] = {}
    for progress in (base or {}, delta or {}):
        for _, entry in _progress_entries(progress):
            copied = copy.deepcopy(entry)
            paper_id = _entry_paper_id(copied)
            key = paper_id or json.dumps(copied, ensure_ascii=False, sort_keys=True)
            if key in positions:
                entries[positions[key]] = copied
            else:
                positions[key] = len(entries)
                entries.append(copied)

    structured = _merge_unique_items(
        list((base or {}).get("all_structured_relationships") or []),
        list((delta or {}).get("all_structured_relationships") or []),
        key_fn=_relation_merge_key,
    )
    rejected = _merge_unique_items(
        list((base or {}).get("rejected_relationships") or []),
        list((delta or {}).get("rejected_relationships") or []),
        key_fn=_relation_merge_key,
    )
    quarantined = _merge_unique_items(
        list((base or {}).get("quarantined_relationships") or []),
        list((delta or {}).get("quarantined_relationships") or []),
        key_fn=_relation_merge_key,
    )
    statements = _merge_unique_items(
        list((base or {}).get("all_relationships") or []),
        list((delta or {}).get("all_relationships") or []),
        key_fn=lambda value: str(value),
    )
    result = copy.deepcopy(base or {})
    result.update(
        {
            "completed_indices": list(range(1, len(entries) + 1)),
            "all_keywords": {
                str(index): entry for index, entry in enumerate(entries, start=1)
            },
            "all_relationships": statements,
            "all_structured_relationships": structured,
            "rejected_relationships": rejected,
            "quarantined_relationships": quarantined,
        }
    )
    return result


def _validate_theme(
    *,
    theme: str,
    progress: dict[str, Any],
    records_by_id: dict[str, dict[str, Any]],
    records_by_title: dict[str, dict[str, Any]],
    schema: SchemaCatalog,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    constrained = copy.deepcopy(progress)
    constrained["all_structured_relationships"] = []
    constrained["all_relationships"] = []
    constrained.setdefault("constraint_meta", {})
    entity_by_paper, title_by_paper = _paper_entity_index(progress)
    for slot, entry in _progress_entries(constrained):
        paper_id = _entry_paper_id(entry) or (
            f"paper_{int(slot):03d}" if slot.isdigit() else f"paper_{slot}"
        )
        record = records_by_id.get(paper_id) or {}
        ontology = entry.get("ontology") or {}
        entities = [
            {"name": str(name), "type": str(entity_type)}
            for name, entity_type in ontology.items()
            if str(name).strip()
        ]
        entry["focal_method_resolution"] = resolve_focal_method_coreferences(
            record, entities
        )
    quarantine: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    rules: Counter[str] = Counter()

    for raw in progress.get("all_structured_relationships") or []:
        if not isinstance(raw, dict):
            rules["invalid_relationship_shape"] += 1
            quarantine.append(
                {
                    "theme": theme,
                    "failed_rules": ["invalid_relationship_shape"],
                    "original": raw,
                }
            )
            continue
        item = copy.deepcopy(raw)
        failed: list[str] = []
        soft: list[str] = []
        paper_ids = _relation_paper_ids(item)
        if len(paper_ids) != 1:
            failed.append("invalid_paper_id")
        paper_id = paper_ids[0] if len(paper_ids) == 1 else ""
        if paper_id and paper_id not in records_by_id:
            title = title_by_paper.get(paper_id, "")
            matched = records_by_title.get(surface_key(title)) if title else None
            if matched and matched.get("paper_id"):
                paper_id = str(matched["paper_id"])
                paper_ids = [paper_id]
            else:
                failed.append("unknown_paper_id")

        source_raw = str(item.get("source") or "").strip()
        target_raw = str(item.get("target") or "").strip()
        relation_raw = str(item.get("relation") or item.get("relation_label") or "").strip()
        relation = canonical_relation_key(relation_raw)
        paper_entities = entity_by_paper.get(paper_id, {})
        source_match = paper_entities.get(surface_key(source_raw))
        target_match = paper_entities.get(surface_key(target_raw))
        if not source_match:
            failed.append("source_not_extracted")
        if not target_match:
            failed.append("target_not_extracted")
        source, source_type = source_match or (source_raw, "")
        target, target_type = target_match or (target_raw, "")
        if source_match and not source_type:
            failed.append("missing_source_type")
        if target_match and not target_type:
            failed.append("missing_target_type")
        if source and target and surface_key(source) == surface_key(target):
            failed.append("self_loop")
        if source_type and not schema.valid_entity_type(source_type):
            failed.append("invalid_source_type")
        if target_type and not schema.valid_entity_type(target_type):
            failed.append("invalid_target_type")
        if not schema.relation_allowed(relation):
            failed.append("unknown_relation")
        elif source_type and target_type and not schema.domain_range_valid(
            relation, source_type, target_type
        ):
            failed.append("domain_range_mismatch")

        evidence_parts = _evidence_parts(item)
        evidence = " ".join(evidence_parts)
        record = records_by_id.get(paper_id, {})
        evidence_locations, exact_evidence_parts = locate_evidence_parts(
            record, evidence_parts
        )
        evidence_fields = {str(location.get("field") or "") for location in evidence_locations}
        preferred_field = next(iter(evidence_fields)) if len(evidence_fields) == 1 else ""
        evidence_span, evidence_span_error = build_exact_evidence_span(
            record, source=source, relation=relation_raw or relation, target=target,
            preferred_field=preferred_field,
        )
        evidence_status = "verified_exact" if evidence_span is not None else "legacy_unverified"
        normalized_evidence_parts = [
            normalized_text(part) for part in evidence_parts if normalized_text(part)
        ]
        normalized_evidence = "".join(normalized_evidence_parts)
        if not normalized_evidence_parts or len(evidence_locations) != len(
            normalized_evidence_parts
        ):
            failed.append("evidence_not_in_title_or_abstract")
        elif evidence_span is None:
            failed.append("evidence_span_unverified")
        else:
            if normalized_text(source) not in normalized_evidence:
                soft.append("source_not_literal_in_evidence")
            if normalized_text(target) not in normalized_evidence:
                soft.append("target_not_literal_in_evidence")

        failed = list(dict.fromkeys(failed))
        soft = list(dict.fromkeys(soft))
        for rule in failed:
            rules[rule] += 1
        item.update(
            {
                "source": source,
                "target": target,
                "relation": relation,
                "original_relation": relation_raw,
                "canonical_relation": relation,
                "relation_mapping_reason": "core_or_approved_schema_exact_match"
                if schema.relation_allowed(relation)
                else "unmapped",
                "paper_id": paper_id,
                "paper_ids": paper_ids,
                "source_type": source_type,
                "target_type": target_type,
                "constraint_warnings": soft,
                "submitted_evidence": copy.deepcopy(item.get("evidence")),
                "evidence_text": (
                    exact_evidence_parts[0]
                    if len(exact_evidence_parts) == 1
                    else exact_evidence_parts
                ),
                "evidence_locations": evidence_locations,
                "evidence_span": evidence_span,
                "evidence_status": evidence_status,
                "evidence_span_error": evidence_span_error,
            }
        )
        if failed:
            quarantine.append(
                {
                    "relationship_id": "quarantine:" + hashlib.sha256(
                        f"{paper_id}\0{source}\0{relation}\0{target}".encode("utf-8")
                    ).hexdigest()[:24],
                    "theme": theme,
                    "paper_id": paper_id,
                    "source": source,
                    "source_type": source_type,
                    "relation": relation,
                    "original_relation": relation_raw,
                    "target": target,
                    "target_type": target_type,
                    "evidence": evidence,
                    "submitted_evidence": copy.deepcopy(raw.get("evidence")),
                    "original_evidence": copy.deepcopy(raw.get("evidence")),
                    "rejection_reason": failed[0] if failed else "validation_failed",
                    "validation_stage": "pre_canonicalization_evidence_and_schema",
                    "evidence_text": (
                        exact_evidence_parts[0]
                        if len(exact_evidence_parts) == 1
                        else exact_evidence_parts
                    ),
                    "evidence_locations": evidence_locations,
                "evidence_span": evidence_span,
                "evidence_status": evidence_status,
                "evidence_span_error": evidence_span_error,
                    "failed_rules": failed,
                    "warnings": soft,
                    "original": raw,
                }
            )
            continue
        if soft:
            warnings.append(
                {
                    "theme": theme,
                    "paper_id": paper_id,
                    "source": source,
                    "relation": relation,
                    "target": target,
                    "warnings": soft,
                }
            )
        constrained["all_structured_relationships"].append(item)
        statement = str(item.get("statement") or "").strip()
        if not statement:
            statement = f"{source} {relation.replace('_', ' ')} {target}."
        constrained["all_relationships"].append(statement)

    constrained["constraint_meta"].update(
        {
            "theme": theme,
            "source_relationship_count": len(progress.get("all_structured_relationships") or []),
            "accepted_relationship_count": len(constrained["all_structured_relationships"]),
            "quarantined_relationship_count": len(quarantine),
            "warning_count": len(warnings),
        }
    )
    constrained["quarantined_relationships"] = quarantine
    return constrained, quarantine, warnings, rules


def validate_run_progress(
    run_root: Path,
    structured_records: list[dict[str, Any]],
    schema: SchemaCatalog,
    *,
    paper_ids: set[str] | None = None,
) -> ValidationResult:
    wanted_paper_ids = {
        str(value).strip() for value in (paper_ids or set()) if str(value).strip()
    }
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
    merged: dict[str, Any] = {
        "completed_indices": [],
        "all_keywords": {},
        "all_relationships": [],
        "all_structured_relationships": [],
        "rejected_relationships": [],
        "quarantined_relationships": [],
    }
    full_raw_merged = merge_raw_run_progress(run_root)
    raw_merged = (
        filter_progress_by_paper_ids(full_raw_merged, wanted_paper_ids)
        if wanted_paper_ids
        else full_raw_merged
    )
    quarantine: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    rule_counts: Counter[str] = Counter()
    theme_outputs: dict[str, str] = {}
    source_relation_count = 0
    slot = 1

    theme_dirs = sorted(
        (
            path
            for path in run_root.iterdir()
            if path.is_dir() and (path / "theme_meta.json").is_file()
        ),
        key=lambda path: path.name,
    )
    for theme_dir in theme_dirs:
        progress_path = theme_dir / "methods_run" / "progress.json"
        if not progress_path.is_file():
            raise FileNotFoundError(f"Missing raw theme progress: {progress_path}")
        meta = _read_json(theme_dir / "theme_meta.json")
        theme = str(meta.get("top_theme") or theme_dir.name)
        full_progress = _read_json(progress_path)
        progress = (
            filter_progress_by_paper_ids(full_progress, wanted_paper_ids)
            if wanted_paper_ids
            else full_progress
        )
        if wanted_paper_ids and not (progress.get("all_keywords") or {}):
            continue
        constrained, rejected, soft, counts = _validate_theme(
            theme=theme,
            progress=progress,
            records_by_id=records_by_id,
            records_by_title=records_by_title,
            schema=schema,
        )
        constrained_path = progress_path.with_name("progress.constrained.json")
        constrained_to_write = constrained
        if wanted_paper_ids and constrained_path.is_file():
            constrained_to_write = merge_progress_payloads(
                _read_json(constrained_path), constrained
            )
            constrained_to_write["constraint_meta"] = {
                "theme": theme,
                "source_relationship_count": len(
                    full_progress.get("all_structured_relationships") or []
                ),
                "accepted_relationship_count": len(
                    constrained_to_write.get("all_structured_relationships") or []
                ),
                "quarantined_relationship_count": len(
                    constrained_to_write.get("quarantined_relationships") or []
                ),
                "incremental_update": True,
                "new_paper_ids": sorted(wanted_paper_ids),
            }
        _atomic_json(constrained_path, constrained_to_write)
        theme_outputs[theme] = str(constrained_path)
        quarantine.extend(rejected)
        warnings.extend(soft)
        rule_counts.update(counts)
        source_relation_count += len(progress.get("all_structured_relationships") or [])

        for _, entry in _progress_entries(constrained):
            merged["completed_indices"].append(slot)
            merged["all_keywords"][str(slot)] = copy.deepcopy(entry)
            slot += 1
        merged["all_relationships"].extend(constrained["all_relationships"])
        merged["all_structured_relationships"].extend(
            constrained["all_structured_relationships"]
        )
        merged["rejected_relationships"].extend(
            constrained.get("rejected_relationships") or []
        )
        merged["quarantined_relationships"].extend(rejected)

    return ValidationResult(
        raw_merged_progress=raw_merged,
        merged_progress=merged,
        quarantine=quarantine,
        warnings=warnings,
        theme_outputs=theme_outputs,
        rule_counts=dict(rule_counts),
        source_relation_count=source_relation_count,
        accepted_relation_count=len(merged["all_structured_relationships"]),
    )
