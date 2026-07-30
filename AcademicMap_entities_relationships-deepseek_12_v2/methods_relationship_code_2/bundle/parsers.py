"""Read and normalize per-paper extraction artifacts for bundle construction."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from ..resources import resource_path


EXTRA_VERB_SURFACE_TO_KEY: dict[str, str] = {"evaluated on": "evaluated_on"}
GENERIC_ENTITY_NAMES = {
    "accuracy", "adaptability", "bias", "efficiency", "effectiveness",
    "generalization", "performance", "robustness", "scalability", "safety",
    "quality", "result", "results", "score", "scores",
}
_SURFACE_HYPHENS = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
})


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "-", str(text or "").strip().lower()).strip("-")
    return cleaned or "unknown"


def _collapse_repeated_phrases(text: str) -> str:
    words = str(text or "").split()
    if not words:
        return ""
    changed = True
    while changed:
        changed = False
        i = 0
        out: list[str] = []
        while i < len(words):
            collapsed = False
            max_span = min(4, (len(words) - i) // 2)
            for span in range(max_span, 0, -1):
                left = [w.casefold().strip(".,;:()[]{}") for w in words[i:i + span]]
                right = [w.casefold().strip(".,;:()[]{}") for w in words[i + span:i + 2 * span]]
                if left and left == right:
                    out.extend(words[i:i + span])
                    i += 2 * span
                    changed = True
                    collapsed = True
                    break
            if collapsed:
                continue
            out.append(words[i])
            i += 1
        words = out
    cleaned: list[str] = []
    for word in words:
        current = word.casefold().strip(".,;:()[]{}")
        previous = cleaned[-1].casefold().strip(".,;:()[]{}") if cleaned else ""
        if previous == f"{current}-based":
            continue
        cleaned.append(word)
    return " ".join(cleaned)


def normalize_entity_name(name: str) -> str:
    text = unicodedata.normalize("NFKC", str(name or "")).translate(_SURFACE_HYPHENS)
    text = text.strip().strip("\"'`“”‘’")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    text = text.strip(" .;:,")
    text = _collapse_repeated_phrases(text)
    text = re.sub(r"\blarge language model-based agent-based\b", "large language model-based agent", text, flags=re.IGNORECASE)
    return text.strip()


def _paper_id_from_index(index: int | str | None) -> str:
    try:
        value = int(index)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return f"paper_{_slugify(str(index or 'unknown'))}"
    return f"paper_{value:03d}"


def _read_json(path: Path, fallback: Any) -> Any:
    if not path.is_file():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def _surface_from_yaml_key(key: str) -> str:
    return key.replace("_", " ").strip()


def _load_verb_phrases_and_keys() -> list[tuple[str, str]]:
    path = resource_path("ontology_relations.yaml")
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    rel_types = doc.get("relation_types") or {}
    pairs: list[tuple[str, str]] = []
    for key in rel_types:
        if isinstance(key, str):
            pairs.append((_surface_from_yaml_key(key).lower(), key))
    for surface, key in EXTRA_VERB_SURFACE_TO_KEY.items():
        pairs.append((surface.lower(), key))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def _compile_verb_patterns(verb_pairs: list[tuple[str, str]]) -> list[tuple[re.Pattern[str], str]]:
    patterns: list[tuple[re.Pattern[str], str]] = []
    for surface, key in verb_pairs:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(surface) + r"(?![A-Za-z0-9])"
        patterns.append((re.compile(pattern, re.IGNORECASE), key))
    return patterns


def parse_relationship_line(
    line: str,
    verb_patterns: list[tuple[re.Pattern[str], str]],
) -> tuple[str, str, str] | None:
    sentence = line.strip()
    if not sentence:
        return None
    if sentence.endswith("."):
        sentence = sentence[:-1].strip()
    for pattern, key in verb_patterns:
        match = pattern.search(sentence)
        if not match:
            continue
        start, end = match.span()
        source = sentence[:start].strip()
        target = sentence[end:].strip()
        if source and target:
            return source, key, target
    return None


def _canonicalize_name(name: str, synonym_map: dict[str, str]) -> str:
    current = normalize_entity_name(str(name or "").strip())
    lower_map = {str(k).lower(): str(v).strip() for k, v in synonym_map.items() if str(k).strip()}
    seen: set[str] = set()
    while current and current.lower() not in seen:
        seen.add(current.lower())
        if current in synonym_map:
            current = normalize_entity_name(str(synonym_map[current]).strip())
            continue
        next_value = lower_map.get(current.lower())
        if next_value and next_value != current:
            current = normalize_entity_name(next_value)
            continue
        break
    return current


def _canonicalize_statement(line: str, synonym_map: dict[str, str]) -> str:
    out = str(line or "")
    # Longest variants first avoids replacing "3DGS" inside a longer alias later.
    for variant, canonical in sorted(synonym_map.items(), key=lambda item: len(item[0]), reverse=True):
        if not variant:
            continue
        out = re.sub(
            rf"(?<![A-Za-z0-9]){re.escape(variant)}(?![A-Za-z0-9])",
            canonical,
            out,
            flags=re.IGNORECASE,
        )
    return out


def _surface_key(name: str) -> str:
    text = unicodedata.normalize("NFKC", str(name or "")).translate(_SURFACE_HYPHENS)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*([/:])\s*", r"\1", text)
    text = re.sub(r"[\s_-]+", " ", text)
    return text.casefold()


def _surface_canonical_score(name: str) -> tuple[int, int, str]:
    stripped = str(name or "").strip()
    letters = [ch for ch in stripped if ch.isalpha()]
    is_short_acronym = bool(letters) and len(letters) <= 10 and all(ch.isupper() for ch in letters)
    has_title_shape = any(word[:1].isupper() for word in re.split(r"[\s_/-]+", stripped) if word)
    has_mixed_case = any(ch.isupper() for ch in stripped) and any(ch.islower() for ch in stripped)
    score = (3 if is_short_acronym else 0) + (2 if has_title_shape else 0) + (1 if has_mixed_case else 0)
    return score, -len(stripped), stripped


def _augment_surface_synonyms(step2_dir: Path, synonym_map: dict[str, str]) -> dict[str, str]:
    progress = _read_json(step2_dir / "progress.json", {})
    groups: dict[str, list[str]] = defaultdict(list)

    for info in (progress.get("all_keywords") or {}).values():
        if not isinstance(info, dict):
            continue
        for raw_name in info.get("keywords") or []:
            name = str(raw_name or "").strip()
            if not name:
                continue
            key = _surface_key(name)
            if key:
                groups[key].append(name)

    rel_path = step2_dir / "relationships.txt"
    if rel_path.is_file():
        verb_patterns = _compile_verb_patterns(_load_verb_phrases_and_keys())
        for raw in rel_path.read_text(encoding="utf-8").splitlines():
            parsed = parse_relationship_line(str(raw or "").strip(), verb_patterns)
            if not parsed:
                continue
            source, _, target = parsed
            for name in (source, target):
                key = _surface_key(name)
                if key:
                    groups[key].append(name)

    augmented = dict(synonym_map)
    for variants in groups.values():
        unique = sorted(set(v for v in variants if v))
        if len(unique) < 2:
            continue
        canonical = max(unique, key=_surface_canonical_score)
        for variant in unique:
            if variant != canonical and variant not in augmented:
                augmented[variant] = canonical
    return augmented


def parse_keywords_global(path: Path, synonym_map: dict[str, str]) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Return entity type map and per-canonical aliases from keywords_global.txt."""
    entity_types: dict[str, str] = {}
    aliases: dict[str, set[str]] = defaultdict(set)
    if not path.is_file():
        return entity_types, aliases

    entity_line = re.compile(r"^\s*(.+?)(?:\s+\[([^\]]+)\])?\s*$")
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("paper "):
            continue
        match = entity_line.match(raw)
        if not match:
            continue
        name = match.group(1).strip()
        if not name:
            continue
        etype = (match.group(2) or "").strip()
        canonical = _canonicalize_name(name, synonym_map)
        aliases[canonical].add(name)
        if etype:
            entity_types[canonical] = etype

    for variant, canonical in synonym_map.items():
        canonical_name = _canonicalize_name(canonical, synonym_map)
        aliases[canonical_name].add(variant)
        aliases[canonical_name].add(canonical_name)

    return entity_types, aliases


def load_papers(step2_dir: Path, synonym_map: dict[str, str]) -> dict[str, dict[str, Any]]:
    progress = _read_json(step2_dir / "progress.json", {})
    raw_papers = progress.get("all_keywords") or {}
    papers: dict[str, dict[str, Any]] = {}
    for slot, info in raw_papers.items():
        if not isinstance(info, dict):
            continue
        source_index = info.get("source_paper_index") or slot
        academic_paper_id = str(info.get("academic_paper_id") or "").strip()
        paper_id = academic_paper_id or _paper_id_from_index(source_index)
        keywords = [_canonicalize_name(str(k), synonym_map) for k in (info.get("keywords") or [])]
        ontology = {
            _canonicalize_name(str(name), synonym_map): str(etype)
            for name, etype in (info.get("ontology") or {}).items()
        }
        papers[paper_id] = {
            "paper_id": paper_id,
            "entity_paper_id": _paper_id_from_index(source_index),
            "academic_paper_id": academic_paper_id,
            "slot": int(slot) if str(slot).isdigit() else slot,
            "source_paper_index": source_index,
            "source_order": info.get("source_order"),
            "run_index": info.get("run_index"),
            "title": info.get("title", ""),
            "keywords": sorted(set(k for k in keywords if k)),
            "ontology": ontology,
        }
    return papers


def load_per_paper_relationships(step2_dir: Path, synonym_map: dict[str, str]) -> dict[str, set[str]]:
    """Read child progress files to preserve paper-level provenance."""
    by_paper: dict[str, set[str]] = defaultdict(set)
    for child in sorted(step2_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 10**9):
        if not child.is_dir() or not child.name.isdigit():
            continue
        progress = _read_json(child / "progress.json", {})
        for slot, info in (progress.get("all_keywords") or {}).items():
            source_index = info.get("source_paper_index") if isinstance(info, dict) else None
            academic_paper_id = str(info.get("academic_paper_id") or "").strip() if isinstance(info, dict) else ""
            paper_id = academic_paper_id or _paper_id_from_index(source_index or slot or child.name)
            for line in progress.get("all_relationships") or []:
                normalized = _canonicalize_statement(str(line).strip(), synonym_map)
                if normalized:
                    by_paper[normalized].add(paper_id)
    return by_paper


def infer_relationship_papers(
    source: str,
    target: str,
    statement: str,
    exact_statement_papers: dict[str, set[str]],
    papers: dict[str, dict[str, Any]],
) -> list[str]:
    if statement in exact_statement_papers:
        return sorted(exact_statement_papers[statement])

    candidates: list[str] = []
    for paper_id, paper in papers.items():
        keywords = set(paper.get("keywords") or [])
        if source in keywords or target in keywords:
            candidates.append(paper_id)
    return sorted(candidates)


def _canonical_relation_key(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    normalized = raw.lower().replace("-", " ").replace("_", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for surface, key in _load_verb_phrases_and_keys():
        if normalized == surface.lower():
            return key
    return normalized.replace(" ", "_")


def _relationship_statement(source: str, relation: str, target: str) -> str:
    return f"{source} {_canonical_relation_key(relation).replace('_', ' ')} {target}."


def _reject_relationship_reason(source: str, relation: str, target: str, paper_ids: list[str]) -> str:
    if not source or not relation or not target:
        return "missing_endpoint_or_relation"
    if not paper_ids:
        return "missing_paper_id"
    if source.casefold() == target.casefold():
        return "self_loop"
    if source.casefold() in GENERIC_ENTITY_NAMES or target.casefold() in GENERIC_ENTITY_NAMES:
        return "generic_endpoint"
    return ""


def _group_relationship(
    grouped: dict[tuple[str, str, str], dict[str, Any]],
    source: str,
    relation: str,
    target: str,
    statement: str,
    paper_ids: list[str],
    evidence: str = "",
    confidence: float | None = None,
) -> None:
    key = (source, relation, target)
    item = grouped.setdefault(
        key,
        {
            "id": f"rel:{_slugify(source)}:{relation}:{_slugify(target)}",
            "source": source,
            "target": target,
            "relation": relation,
            "relation_label": relation.replace("_", " "),
            "statements": [],
            "evidence": [],
            "paper_ids": set(),
            "count": 0,
            "confidence_values": [],
        },
    )
    item["statements"].append(statement)
    if evidence:
        item["evidence"].append(evidence)
    item["paper_ids"].update(paper_ids)
    if confidence is not None:
        item["confidence_values"].append(confidence)
    item["count"] += 1


def _read_structured_relationship_items(step2_dir: Path, progress: dict[str, Any]) -> list[dict[str, Any]]:
    items = progress.get("all_structured_relationships") or []
    if isinstance(items, list) and items:
        return [item for item in items if isinstance(item, dict)]
    path = step2_dir / "relationships_structured.json"
    payload = _read_json(path, [])
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    return []


def load_structured_relationships(
    step2_dir: Path,
    synonym_map: dict[str, str],
    progress: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_items = _read_structured_relationship_items(step2_dir, progress)
    if not raw_items:
        return [], []

    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    rejected: list[dict[str, Any]] = []
    for raw in raw_items:
        source = _canonicalize_name(str(raw.get("source", "")), synonym_map)
        target = _canonicalize_name(str(raw.get("target", "")), synonym_map)
        relation = _canonical_relation_key(str(raw.get("relation", "")))
        paper_ids = raw.get("paper_ids") or ([raw.get("paper_id")] if raw.get("paper_id") else [])
        paper_ids = sorted({str(pid) for pid in paper_ids if str(pid or "").strip()})
        reason = _reject_relationship_reason(source, relation, target, paper_ids)
        statement = _relationship_statement(source, relation, target) if source and relation and target else str(raw.get("statement", ""))
        if reason:
            rejected.append({
                "reason": reason,
                "source": source,
                "relation": relation,
                "target": target,
                "statement": statement,
                "paper_ids": paper_ids,
            })
            continue
        try:
            confidence = float(raw.get("confidence")) if raw.get("confidence") is not None else None
        except (TypeError, ValueError):
            confidence = None
        _group_relationship(
            grouped,
            source,
            relation,
            target,
            statement,
            paper_ids,
            evidence=str(raw.get("evidence", "")).strip(),
            confidence=confidence,
        )

    relationships = _finalize_grouped_relationships(grouped)
    return relationships, rejected


def _finalize_grouped_relationships(grouped: dict[tuple[str, str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    relationships: list[dict[str, Any]] = []
    for item in grouped.values():
        item["statements"] = sorted(set(item["statements"]))
        item["evidence"] = sorted(set(item.get("evidence") or []))
        item["paper_ids"] = sorted(item["paper_ids"])
        confidence_values = item.pop("confidence_values", [])
        if confidence_values:
            item["confidence"] = round(sum(confidence_values) / len(confidence_values), 4)
        relationships.append(item)
    relationships.sort(key=lambda r: (r["source"].lower(), r["relation"], r["target"].lower()))
    return relationships


def load_relationships(
    step2_dir: Path,
    synonym_map: dict[str, str],
    papers: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Any], list[dict[str, Any]]]:
    progress = _read_json(step2_dir / "progress.json", {})
    structured_relationships, structured_rejected = load_structured_relationships(step2_dir, synonym_map, progress)
    if structured_relationships:
        return structured_relationships, [], structured_rejected

    rel_path = step2_dir / "relationships.txt"
    if not rel_path.is_file():
        return [], [], structured_rejected

    verb_patterns = _compile_verb_patterns(_load_verb_phrases_and_keys())
    exact_statement_papers = load_per_paper_relationships(step2_dir, synonym_map)
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    unparsed: list[str] = []
    rejected: list[dict[str, Any]] = list(structured_rejected)

    for raw in rel_path.read_text(encoding="utf-8").splitlines():
        line = _canonicalize_statement(raw.strip(), synonym_map)
        if not line:
            continue
        parsed = parse_relationship_line(line, verb_patterns)
        if not parsed:
            unparsed.append(line)
            continue
        source, rel_key, target = parsed
        source = _canonicalize_name(source, synonym_map)
        target = _canonicalize_name(target, synonym_map)
        paper_ids = infer_relationship_papers(source, target, line, exact_statement_papers, papers)
        reason = _reject_relationship_reason(source, rel_key, target, paper_ids)
        if reason:
            rejected.append({
                "reason": reason,
                "source": source,
                "relation": rel_key,
                "target": target,
                "statement": line,
                "paper_ids": paper_ids,
            })
            continue
        _group_relationship(grouped, source, rel_key, target, line, paper_ids)

    return _finalize_grouped_relationships(grouped), unparsed, rejected


def load_academic_records(path: Path | None) -> dict[str, dict[str, Any]]:
    if not path or not path.is_file():
        return {}
    payload = _read_json(path, [])
    if not isinstance(payload, list):
        return {}
    records: dict[str, dict[str, Any]] = {}
    for item in payload:
        if not isinstance(item, dict):
            continue
        paper_id = str(item.get("paper_id") or "")
        if paper_id:
            records[paper_id] = item
    return records
