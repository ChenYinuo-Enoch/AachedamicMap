"""Parse structured sections returned by the extraction model."""

from __future__ import annotations

import json
import re

from ..shared.request_metrics import clean_reasoning_output
from .normalization import (
    _canonical_relation_key,
    _parse_relationship_triplet,
    _relationship_statement,
    normalize_entity_name,
)
from .resources import get_valid_entity_types


def _parse_relationship_json_array(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def _structured_relations_from_section(section_text: str) -> tuple[list[str], list[dict], list[str]]:
    relationships: list[str] = []
    structured: list[dict] = []
    rejected: list[str] = []

    json_items = _parse_relationship_json_array(section_text)
    if json_items:
        for item in json_items:
            source = normalize_entity_name(str(item.get("source", "")))
            target = normalize_entity_name(str(item.get("target", "")))
            relation = _canonical_relation_key(str(item.get("relation", "")))
            if not source or not target or not relation:
                rejected.append(json.dumps(item, ensure_ascii=False))
                continue
            clean = {
                "source": source,
                "relation": relation,
                "target": target,
                "evidence": str(item.get("evidence", "")).strip(),
                "confidence": item.get("confidence", None),
            }
            structured.append(clean)
            relationships.append(_relationship_statement(source, relation, target))
        return relationships, structured, rejected

    for raw_line in section_text.strip().splitlines():
        line = re.sub(r'^[-•*]\s*|^\d+[\.\)]\s+', '', raw_line.strip())
        if not line:
            continue
        parsed = _parse_relationship_triplet(line)
        if not parsed:
            rejected.append(line)
            continue
        source, relation, target = parsed
        structured.append({
            "source": source,
            "relation": relation,
            "target": target,
            "evidence": "",
            "confidence": None,
        })
        relationships.append(_relationship_statement(source, relation, target))
    return relationships, structured, rejected


def parse_extraction_response(
    response: str,
) -> tuple[list[str], list[str], list[dict], dict[str, str], dict[str, str], dict]:
    """解析 LLM 提取响应。

    Returns:
        (keywords, relationships, structured_relationships, synonyms, ontology_map, diagnostics)
        ontology_map: {实体名: 类型}，如 {"NeRF": "Method"}
        diagnostics: 调试信息（被丢弃的 ONTOLOGY 行及原因；各段是否被匹配）。
    """
    keywords, relationships = [], []
    structured_relationships: list[dict] = []
    synonyms: dict[str, str] = {}
    ontology_map: dict[str, str] = {}
    diagnostics: dict = {
        "kw_section_found": False,
        "onto_section_found": False,
        "rel_section_found": False,
        "syn_section_found": False,
        "discarded_onto_lines": [],  # list of (raw_line, reason)
        "discarded_relationship_lines": [],
    }

    response = clean_reasoning_output(response)
    response = re.sub(r"<redacted_thinking>.*?</redacted_thinking>", "", response, flags=re.DOTALL).strip()

    kw_match = re.search(r"###KEYWORDS###(.*?)(?:###ONTOLOGY###|###RELATIONSHIPS###|$)", response, re.DOTALL)
    onto_match = re.search(r"###ONTOLOGY###(.*?)(?:###RELATIONSHIPS###|$)", response, re.DOTALL)
    rel_match = re.search(r"###RELATIONSHIPS###(.*?)(?:###SYNONYMS###|$)", response, re.DOTALL)
    syn_match = re.search(r"###SYNONYMS###(.*)$", response, re.DOTALL)

    diagnostics["kw_section_found"] = bool(kw_match)
    diagnostics["onto_section_found"] = bool(onto_match)
    diagnostics["rel_section_found"] = bool(rel_match)
    diagnostics["syn_section_found"] = bool(syn_match)

    if kw_match:
        for line in kw_match.group(1).strip().splitlines():
            line = re.sub(r'^[-•*]\s*|^\d+[\.\)]\s+', '', line.strip())
            if line:
                keywords.append(line)

    if onto_match:
        _VALID_TYPES = get_valid_entity_types()
        for raw_line in onto_match.group(1).strip().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                parts = re.split(r"\s*(?::|：|-|–|—)\s*", line, maxsplit=1)
            if len(parts) != 2:
                diagnostics["discarded_onto_lines"].append(
                    (raw_line, "missing TAB separator")
                )
                continue
            type_tok = parts[0].strip()
            if type_tok not in _VALID_TYPES:
                diagnostics["discarded_onto_lines"].append(
                    (raw_line, f"left side '{type_tok}' is not a valid type")
                )
                continue
            ontology_map[parts[1].strip()] = type_tok

    if rel_match:
        relationships, structured_relationships, rejected = _structured_relations_from_section(rel_match.group(1))
        diagnostics["discarded_relationship_lines"].extend(rejected)

    if syn_match:
        syn_text = syn_match.group(1).strip()
        json_match = re.search(r"\{.*\}", syn_text, re.DOTALL)
        if json_match:
            try:
                synonyms = json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

    return keywords, relationships, structured_relationships, synonyms, ontology_map, diagnostics
