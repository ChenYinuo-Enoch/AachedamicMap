"""Export Step 2 graph artifacts as a frontend-ready JSON bundle.

This reads the offline extraction outputs and turns them into a JSON payload
that an AcademicMap-style frontend can consume directly:

- progress.json
- keywords_global.txt
- relationships.txt
- synonym_map.json
- communities.json / community_reports.json when present

The resulting JSON is meant to be consumed by an AcademicMap-style Flask
viewer, where graph scope is controlled by paper_id / category filters.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ..resources import resource_path

from .parsers import (
    _augment_surface_synonyms,
    _canonical_relation_key,
    _canonicalize_name,
    _canonicalize_statement,
    _collapse_repeated_phrases,
    _compile_verb_patterns,
    _finalize_grouped_relationships,
    _group_relationship,
    _load_verb_phrases_and_keys,
    _paper_id_from_index,
    _read_json,
    _read_structured_relationship_items,
    _reject_relationship_reason,
    _relationship_statement,
    _slugify,
    _surface_canonical_score,
    _surface_from_yaml_key,
    _surface_key,
    infer_relationship_papers,
    load_academic_records,
    load_papers,
    load_per_paper_relationships,
    load_relationships,
    load_structured_relationships,
    normalize_entity_name,
    parse_keywords_global,
    parse_relationship_line,
)


EXTRA_VERB_SURFACE_TO_KEY: dict[str, str] = {
    "evaluated on": "evaluated_on",
}

GENERIC_ENTITY_NAMES = {
    "accuracy",
    "adaptability",
    "bias",
    "efficiency",
    "effectiveness",
    "generalization",
    "performance",
    "robustness",
    "scalability",
    "safety",
    "quality",
    "result",
    "results",
    "score",
    "scores",
}
























_SURFACE_HYPHENS = str.maketrans({
    "‐": "-",
    "‑": "-",
    "‒": "-",
    "–": "-",
    "—": "-",
    "−": "-",
})


































def build_entities(
    papers: dict[str, dict[str, Any]],
    relationships: list[dict[str, Any]],
    entity_types: dict[str, str],
    aliases: dict[str, set[str]],
) -> list[dict[str, Any]]:
    paper_ids_by_entity: dict[str, set[str]] = defaultdict(set)
    types_by_entity: dict[str, Counter[str]] = defaultdict(Counter)

    for paper_id, paper in papers.items():
        for name in paper.get("keywords") or []:
            paper_ids_by_entity[name].add(paper_id)
        for name, etype in (paper.get("ontology") or {}).items():
            if etype:
                types_by_entity[name][etype] += 1

    degree = Counter()
    for rel in relationships:
        source = rel["source"]
        target = rel["target"]
        degree[source] += 1
        degree[target] += 1
        for paper_id in rel.get("paper_ids") or []:
            paper_ids_by_entity[source].add(paper_id)
            paper_ids_by_entity[target].add(paper_id)

    names = set(paper_ids_by_entity) | set(entity_types) | set(aliases)
    entities: list[dict[str, Any]] = []
    for name in sorted(names, key=str.lower):
        etype = entity_types.get(name)
        if not etype and types_by_entity[name]:
            etype = types_by_entity[name].most_common(1)[0][0]
        entities.append(
            {
                "id": f"entity:{_slugify(name)}",
                "name": name,
                "type": etype or "Entity",
                "aliases": sorted(a for a in aliases.get(name, set()) if a != name),
                "paper_ids": sorted(paper_ids_by_entity.get(name, set())),
                "relation_count": int(degree[name]),
            }
        )
    return entities


def build_vis_graph(entities: list[dict[str, Any]], relationships: list[dict[str, Any]]) -> dict[str, Any]:
    connected_names = {
        str(rel.get("source", ""))
        for rel in relationships
        if rel.get("source")
    } | {
        str(rel.get("target", ""))
        for rel in relationships
        if rel.get("target")
    }
    type_colors = {
        "Model": "#0b6e4f",
        "Method": "#d17b0f",
        "Task": "#355070",
        "Object": "#6d597a",
        "Performance_Qualitative": "#b24c63",
        "Performance_Quantitative": "#1f8a70",
        "Entity": "#64748b",
    }
    nodes = [
        {
            "id": entity["name"],
            "label": entity["name"],
            "group": entity["type"],
            "color": type_colors.get(entity["type"], "#64748b"),
            "value": 12 + min(int(entity.get("relation_count", 0)), 18),
            "meta": entity,
        }
        for entity in entities
        if entity["name"] in connected_names
    ]
    edges = [
        {
            "id": rel["id"],
            "from": rel["source"],
            "to": rel["target"],
            "label": rel["relation_label"],
            "title": rel["relation_label"],
            "width": 1.5 + min(int(rel.get("count", 1)), 5),
            "meta": rel,
        }
        for rel in relationships
    ]
    return {"nodes": nodes, "edges": edges}


def enrich_papers_with_academic_taxonomy(
    papers: dict[str, dict[str, Any]],
    academic_records: dict[str, dict[str, Any]],
) -> None:
    by_title = {
        re.sub(r"\s+", " ", str(record.get("title", "")).strip()).lower(): record
        for record in academic_records.values()
        if record.get("title")
    }
    for paper_id, paper in papers.items():
        academic = academic_records.get(paper_id)
        if not academic:
            title_key = re.sub(r"\s+", " ", str(paper.get("title", "")).strip()).lower()
            academic = by_title.get(title_key)
        if not academic:
            continue
        paper["academic_paper_id"] = academic.get("paper_id", "")
        paper["taxonomy"] = {
            "top_theme": academic.get("top_theme", ""),
            "research_field": academic.get("research_field", ""),
            "method_family": academic.get("method_family", ""),
            "method_design": academic.get("method_design", ""),
            "taxonomy_path": academic.get("taxonomy_path", []),
        }


def build_bundle(step2_dir: Path, academic_records_path: Path | None = None) -> dict[str, Any]:
    synonym_map = _read_json(step2_dir / "synonym_map.json", {})
    if not isinstance(synonym_map, dict):
        synonym_map = {}
    synonym_map = {str(k): str(v) for k, v in synonym_map.items()}
    synonym_map = _augment_surface_synonyms(step2_dir, synonym_map)

    papers = load_papers(step2_dir, synonym_map)
    academic_records = load_academic_records(academic_records_path)
    enrich_papers_with_academic_taxonomy(papers, academic_records)
    taxonomy_attached = any("taxonomy" in paper for paper in papers.values())

    entity_types, aliases = parse_keywords_global(step2_dir / "keywords_global.txt", synonym_map)
    relationships, unparsed, rejected_relationships = load_relationships(step2_dir, synonym_map, papers)
    entities = build_entities(papers, relationships, entity_types, aliases)
    orphan_entity_count = sum(1 for entity in entities if int(entity.get("relation_count", 0)) == 0)
    quality_report = {
        "relationship_count": len(relationships),
        "unparsed_relationship_count": len(unparsed),
        "rejected_relationship_count": len(rejected_relationships),
        "relations_without_paper_id": sum(1 for rel in relationships if not rel.get("paper_ids")),
        "self_loop_count": sum(
            1
            for rel in relationships
            if str(rel.get("source", "")).casefold() == str(rel.get("target", "")).casefold()
        ),
        "orphan_entity_count": orphan_entity_count,
        "hidden_orphan_entities_in_graph": orphan_entity_count,
    }

    communities = _read_json(step2_dir / "communities.json", {})
    community_reports = _read_json(step2_dir / "community_reports.json", {})

    return {
        "meta": {
            "built_at": datetime.now().isoformat(timespec="seconds"),
            "source_dir": str(step2_dir),
            "paper_count": len(papers),
            "entity_count": len(entities),
            "relationship_count": len(relationships),
            "unparsed_relationship_count": len(unparsed),
            "rejected_relationship_count": len(rejected_relationships),
            "has_academic_taxonomy": taxonomy_attached,
            "format": "methods_relationship_frontend_bundle_v1",
            "quality_report": quality_report,
        },
        "papers": sorted(papers.values(), key=lambda p: (str(p.get("paper_id", "")))),
        "entities": entities,
        "relationships": relationships,
        "graph": build_vis_graph(entities, relationships),
        "synonym_map": synonym_map,
        "quality_report": quality_report,
        "communities": communities,
        "community_reports": community_reports,
        "unparsed_relationships": unparsed,
        "rejected_relationships": rejected_relationships,
    }


def export_frontend_bundle(
    step2_dir: Path | str,
    output_path: Path | str | None = None,
    academic_records_path: Path | str | None = None,
) -> Path:
    step2 = Path(step2_dir).expanduser().resolve()
    out = Path(output_path).expanduser().resolve() if output_path else step2 / "frontend_bundle.json"
    academic = Path(academic_records_path).expanduser().resolve() if academic_records_path else None
    bundle = build_bundle(step2, academic)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[frontend_bundle] wrote {out}", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export methods_relationship_code_2 outputs as a frontend JSON bundle")
    parser.add_argument("--step2-dir", default="single", help="Directory containing Step 2 outputs")
    parser.add_argument("--output", default=None, help="Output JSON path; defaults to <step2-dir>/frontend_bundle.json")
    parser.add_argument(
        "--academic-records",
        default=None,
        help="Optional AcademicMap structured_output.json to attach taxonomy metadata by paper_id",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_frontend_bundle(args.step2_dir, args.output, args.academic_records)


if __name__ == "__main__":
    main()
