"""Deterministic entity and relationship normalization rules."""

from __future__ import annotations

import logging
import re

from ..resources import resource_path
from .paper_parser import progress_slot_key


logger = logging.getLogger("extract")
RELATION_ONTOLOGY_FILE = "ontology_relations.yaml"
_TRAILING_PAREN_IN_LABEL = re.compile(r"\s*\([^)]+\)$")
_RELATION_SURFACES_CACHE: tuple[str, ...] | None = None
_RELATION_SURFACE_KEY_CACHE: tuple[tuple[str, str], ...] | None = None
GENERIC_ENTITY_NAMES = {
    "accuracy", "adaptability", "bias", "efficiency", "effectiveness",
    "generalization", "performance", "robustness", "scalability", "safety",
    "quality", "result", "results", "score", "scores",
}


def _strip_trailing_paren_label(name: str) -> str:
    return _TRAILING_PAREN_IN_LABEL.sub("", name).strip()


def _ontology_strip_keys_like_keywords(onto: dict[str, str]) -> dict[str, str]:
    """对 ontology 键做与 keywords 相同的行末括号剥离；冲突时保留先出现的类型。"""
    out: dict[str, str] = {}
    for ent, et in onto.items():
        k = _strip_trailing_paren_label(ent)
        if k in out and out[k] != et:
            logger.warning(
                "ontology 键去括号后冲突 %r：类型 %s 与 %s，保留先出现的 %s",
                k,
                out[k],
                et,
                out[k],
            )
        out.setdefault(k, et)
    return out


def _validate_extraction(keywords: list[str], relationships: list[str], paper_title: str):
    if not keywords or not relationships:
        return
    kw_lower = [kw.lower() for kw in keywords]
    for rel in relationships:
        rel_lower = rel.lower()
        if not any(kw in rel_lower for kw in kw_lower):
            logger.warning(
                "关系语句未引用任何已提取关键词: %r (论文: %s)",
                rel[:100], paper_title[:60],
            )


def _relation_surfaces() -> tuple[str, ...]:
    """读取关系本体中的动词短语，用于校验关系句端点。"""
    global _RELATION_SURFACES_CACHE
    if _RELATION_SURFACES_CACHE is not None:
        return _RELATION_SURFACES_CACHE

    try:
        import yaml

        onto_path = resource_path(RELATION_ONTOLOGY_FILE)
        with open(onto_path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        rel_types = doc.get("relation_types") or {}
        surfaces = [str(k).replace("_", " ").strip() for k in rel_types if str(k).strip()]
    except Exception as e:
        logger.warning("读取关系本体失败，关系端点校验将使用空动词表：%s", e)
        surfaces = []

    _RELATION_SURFACES_CACHE = tuple(sorted(set(surfaces), key=len, reverse=True))
    return _RELATION_SURFACES_CACHE


def _relation_surface_key_pairs() -> tuple[tuple[str, str], ...]:
    """Return (surface phrase, ontology key) pairs sorted for longest-match parsing."""
    global _RELATION_SURFACE_KEY_CACHE
    if _RELATION_SURFACE_KEY_CACHE is not None:
        return _RELATION_SURFACE_KEY_CACHE

    try:
        import yaml

        onto_path = resource_path(RELATION_ONTOLOGY_FILE)
        with open(onto_path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        rel_types = doc.get("relation_types") or {}
        pairs = [
            (str(key).replace("_", " ").strip(), str(key).strip())
            for key in rel_types
            if str(key).strip()
        ]
    except Exception as e:
        logger.warning("读取关系本体失败，关系解析将使用空动词表：%s", e)
        pairs = []

    _RELATION_SURFACE_KEY_CACHE = tuple(
        sorted(set(pairs), key=lambda item: len(item[0]), reverse=True)
    )
    return _RELATION_SURFACE_KEY_CACHE


def _canonical_relation_key(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    normalized = raw.lower().replace("-", " ").replace("_", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for surface, key in _relation_surface_key_pairs():
        if normalized == surface.lower():
            return key
    return normalized.replace(" ", "_")


def _collapse_repeated_phrases(text: str) -> str:
    """Collapse obvious adjacent duplicated words/phrases created by synonym replacement."""
    words = str(text or "").split()
    if not words:
        return ""

    changed = True
    while changed:
        changed = False
        i = 0
        new_words: list[str] = []
        while i < len(words):
            collapsed = False
            max_span = min(4, (len(words) - i) // 2)
            for span in range(max_span, 0, -1):
                left = [w.casefold().strip(".,;:()[]{}") for w in words[i:i + span]]
                right = [w.casefold().strip(".,;:()[]{}") for w in words[i + span:i + 2 * span]]
                if left and left == right:
                    new_words.extend(words[i:i + span])
                    i += 2 * span
                    changed = True
                    collapsed = True
                    break
            if collapsed:
                continue
            new_words.append(words[i])
            i += 1
        words = new_words

    cleaned: list[str] = []
    for word in words:
        current = word.casefold().strip(".,;:()[]{}")
        previous = cleaned[-1].casefold().strip(".,;:()[]{}") if cleaned else ""
        if previous == f"{current}-based":
            continue
        cleaned.append(word)
    return " ".join(cleaned)


def normalize_entity_name(name: str) -> str:
    text = str(name or "").strip().strip("\"'`“”‘’")
    text = re.sub(r"\s+", " ", text)
    text = _strip_trailing_paren_label(text)
    text = re.sub(r"\s+([,.;:])$", r"\1", text).strip(" .;:,")
    text = _collapse_repeated_phrases(text)
    text = re.sub(r"\blarge language model-based agent-based\b", "large language model-based agent", text, flags=re.IGNORECASE)
    return text.strip()


def _relationship_statement(source: str, relation: str, target: str) -> str:
    surface = _canonical_relation_key(relation).replace("_", " ")
    return f"{source} {surface} {target}."


def _paper_id_for_relationship(paper: dict) -> str:
    if paper.get("academic_paper_id"):
        return str(paper["academic_paper_id"]).strip()
    try:
        return f"paper_{int(paper.get('index')):03d}"
    except (TypeError, ValueError):
        return f"paper_{progress_slot_key(paper):03d}"


def _entity_type_lookup(name: str, ontology_map: dict[str, str]) -> str:
    if name in ontology_map:
        return ontology_map[name]
    lowered = name.casefold()
    for key, value in ontology_map.items():
        if str(key).casefold() == lowered:
            return value
    return ""


def _structured_lookup(parsed_structured: list[dict]) -> dict[tuple[str, str, str], dict]:
    lookup: dict[tuple[str, str, str], dict] = {}
    for item in parsed_structured:
        source = normalize_entity_name(str(item.get("source", "")))
        target = normalize_entity_name(str(item.get("target", "")))
        relation = _canonical_relation_key(str(item.get("relation", "")))
        if source and target and relation:
            lookup[(source.casefold(), relation, target.casefold())] = item
    return lookup


def _reject_relationship_reason(source: str, relation: str, target: str, paper_id: str) -> str:
    if not source or not relation or not target:
        return "missing_endpoint_or_relation"
    if not paper_id:
        return "missing_paper_id"
    if source.casefold() == target.casefold():
        return "self_loop"
    if source.casefold() in GENERIC_ENTITY_NAMES or target.casefold() in GENERIC_ENTITY_NAMES:
        return "generic_endpoint"
    return ""


def finalize_structured_relationships(
    relationships: list[str],
    parsed_structured: list[dict],
    ontology_map: dict[str, str],
    paper: dict,
) -> tuple[list[dict], list[dict]]:
    paper_id = _paper_id_for_relationship(paper)
    source_index = paper.get("index")
    lookup = _structured_lookup(parsed_structured)
    accepted: list[dict] = []
    rejected: list[dict] = []
    seen: set[tuple[str, str, str, str]] = set()

    for line in relationships:
        parsed = _parse_relationship_triplet(line)
        if not parsed:
            rejected.append({
                "reason": "unparsed_statement",
                "statement": str(line),
                "paper_id": paper_id,
            })
            continue
        source, relation, target = parsed
        key = (source.casefold(), relation, target.casefold())
        original = lookup.get(key, {})
        reason = _reject_relationship_reason(source, relation, target, paper_id)
        statement = _relationship_statement(source, relation, target)
        if reason:
            rejected.append({
                "reason": reason,
                "source": source,
                "relation": relation,
                "target": target,
                "statement": statement,
                "paper_id": paper_id,
            })
            continue
        dedupe_key = (paper_id, source.casefold(), relation, target.casefold())
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        try:
            confidence = float(original.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(confidence, 1.0))
        accepted.append({
            "source": source,
            "relation": relation,
            "relation_label": relation.replace("_", " "),
            "target": target,
            "source_type": _entity_type_lookup(source, ontology_map),
            "target_type": _entity_type_lookup(target, ontology_map),
            "statement": statement,
            "evidence": str(original.get("evidence", "")).strip(),
            "confidence": confidence,
            "paper_id": paper_id,
            "paper_ids": [paper_id],
            "source_paper_index": source_index,
        })

    return accepted, rejected


def _parse_relationship_triplet(line: str) -> tuple[str, str, str] | None:
    text = line.strip()
    if text.endswith("."):
        text = text[:-1].strip()
    for surface, key in _relation_surface_key_pairs():
        rx = re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(surface) + r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        match = rx.search(text)
        if not match:
            continue
        source = normalize_entity_name(text[:match.start()])
        target = normalize_entity_name(text[match.end():])
        if source and target:
            return source, key, target
    return None


def _parse_relationship_endpoints(line: str) -> tuple[str, str] | None:
    """解析 ``Subject verb Object.`` 的实体端点；失败返回 None。"""
    parsed = _parse_relationship_triplet(line)
    if not parsed:
        return None
    source, _, target = parsed
    return source, target


def _replace_standalone_abbreviation(text: str, abbr: str, full: str) -> str:
    """只替换独立缩写，不替换复合实体内部片段，如 ``DoF-Gaussian`` 中的 ``DoF``。"""
    if not abbr or not isinstance(full, str):
        return text
    pattern = re.compile(
        r"(?<![A-Za-z0-9_-])" + re.escape(abbr.strip()) + r"(?![A-Za-z0-9_-])"
    )
    return pattern.sub(full.strip(), text)


def _validate_relationship_endpoints(
    keywords: list[str],
    relationships: list[str],
    ontology_map: dict[str, str],
    paper_title: str,
) -> None:
    """校验关系句 subject/object 必须能在关键词或 ontology 类型表中找到。"""
    known = {kw.strip() for kw in keywords if kw.strip()}
    known.update(k.strip() for k in ontology_map if k.strip())
    if not known:
        return

    known_lower = {k.lower() for k in known}
    for rel in relationships:
        endpoints = _parse_relationship_endpoints(rel)
        if endpoints is None:
            logger.warning(
                "关系句无法解析端点，跳过端点一致性校验: %r (论文: %s)",
                rel[:140],
                paper_title[:60],
            )
            continue
        for ent in endpoints:
            if ent.lower() not in known_lower:
                logger.warning(
                    "关系句端点未出现在关键词/ontology 中: entity=%r rel=%r (论文: %s)",
                    ent,
                    rel[:140],
                    paper_title[:60],
                )
