"""Merge theme outputs and build the unified frontend bundle."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .metrics import PipelineMetrics, subtract_counters
from .settings import _add_methods_to_path, apply_methods_llm_settings
from .theme_stage import load_records


def load_theme_frontend_bundles(run_root: Path) -> list[dict[str, Any]]:
    bundles: list[dict[str, Any]] = []
    for theme_dir in sorted(run_root.iterdir(), key=lambda p: p.name):
        bundle_path = theme_dir / "methods_run" / "frontend_bundle.json"
        meta_path = theme_dir / "theme_meta.json"
        if not bundle_path.is_file() or not meta_path.is_file():
            continue
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        theme_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bundle["_theme_meta"] = theme_meta
        bundles.append(bundle)
    return bundles


def build_cross_theme_progress(theme_bundles: list[dict[str, Any]], out_dir: Path) -> Path:
    """Build a progress.json that lets the original synonym merger run globally."""
    out_dir.mkdir(parents=True, exist_ok=True)
    progress: dict[str, Any] = {
        "completed_indices": [],
        "all_keywords": {},
        "all_relationships": [],
        "all_structured_relationships": [],
        "rejected_relationships": [],
    }
    slot = 1
    for bundle in theme_bundles:
        theme = bundle.get("_theme_meta", {}).get("top_theme", "")
        for paper in bundle.get("papers") or []:
            progress["completed_indices"].append(slot)
            entry = {
                "title": paper.get("title", ""),
                "keywords": paper.get("keywords", []),
                "ontology": paper.get("ontology", {}),
                "top_theme": theme,
                "source_paper_index": paper.get("source_paper_index"),
                "academic_paper_id": paper.get("academic_paper_id"),
            }
            progress["all_keywords"][str(slot)] = entry
            slot += 1

        for rel in bundle.get("relationships") or []:
            statements = rel.get("statements") or []
            progress["all_relationships"].extend(statements)
            for paper_id in rel.get("paper_ids") or []:
                progress["all_structured_relationships"].append({
                    "source": rel.get("source", ""),
                    "relation": rel.get("relation", ""),
                    "target": rel.get("target", ""),
                    "relation_label": rel.get("relation_label", ""),
                    "statement": statements[0] if statements else "",
                    "evidence": (rel.get("evidence") or [""])[0] if isinstance(rel.get("evidence"), list) else rel.get("evidence", ""),
                    "confidence": rel.get("confidence", 0.0),
                    "paper_id": paper_id,
                    "paper_ids": [paper_id],
                })
        progress["rejected_relationships"].extend(bundle.get("rejected_relationships") or [])

    progress_path = out_dir / "progress.json"
    progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    return progress_path


def run_cross_theme_synonyms(
    theme_bundles: list[dict[str, Any]],
    cross_dir: Path,
    llm_settings: dict[str, Any],
    *,
    metrics: PipelineMetrics | None = None,
    new_paper_ids: set[str] | None = None,
) -> Path:
    _add_methods_to_path()
    import entities_synonym  # type: ignore
    import frontend_bundle  # type: ignore
    apply_methods_llm_settings(llm_settings)

    existing_synonym_map: dict[str, str] | None = None
    existing_entity_type_map: dict[str, str] | None = None
    synonym_path = cross_dir / "synonym_map.json"
    if new_paper_ids and synonym_path.is_file():
        payload = json.loads(synonym_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            existing_synonym_map = {
                str(key): str(value) for key, value in payload.items()
            }
    previous_bundle_path = cross_dir / "frontend_bundle.json"
    if new_paper_ids and previous_bundle_path.is_file():
        previous_bundle = json.loads(previous_bundle_path.read_text(encoding="utf-8"))
        existing_entity_type_map = {}
        for entity in previous_bundle.get("entities") or []:
            entity_type = str(
                entity.get("type") or entity.get("core_type") or ""
            ).strip()
            if not entity_type:
                continue
            for name in [entity.get("name")] + list(entity.get("aliases") or []):
                if str(name or "").strip():
                    existing_entity_type_map[str(name).strip()] = entity_type
    progress_path = build_cross_theme_progress(theme_bundles, cross_dir)
    incremental_ids = {
        str(value).strip() for value in (new_paper_ids or set()) if str(value).strip()
    }
    query_entities: set[str] | None = None
    if incremental_ids:
        query_entities = set()
        manifest_found = False
        for bundle in theme_bundles:
            theme_slug = str(
                (bundle.get("_theme_meta") or {}).get("theme_slug") or ""
            ).strip()
            manifest_path = (
                cross_dir.parent
                / theme_slug
                / "methods_run"
                / "incremental_unmatched_entities.json"
            )
            if not theme_slug or not manifest_path.is_file():
                continue
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_paper_ids = {
                str(value).strip()
                for value in payload.get("new_paper_ids") or []
                if str(value).strip()
            }
            if not (manifest_paper_ids & incremental_ids):
                continue
            manifest_found = True
            query_entities.update(
                str(value).strip()
                for value in payload.get("unmatched_entities") or []
                if str(value).strip()
            )
        if not manifest_found:
            progress_payload = json.loads(progress_path.read_text(encoding="utf-8"))
            query_entities = {
                str(keyword).strip()
                for entry in (progress_payload.get("all_keywords") or {}).values()
                if str(
                    entry.get("academic_paper_id")
                    or entry.get("paper_id")
                    or ""
                ).strip()
                in incremental_ids
                for keyword in entry.get("keywords") or []
                if str(keyword).strip()
            }
    timing_context = metrics.timed_stage(
        "cross_theme_synonym",
        metadata={
            "mode": metrics.payload.get("mode", "") if metrics else "",
            "progress_path": str(progress_path),
            "theme_count": len(theme_bundles),
        },
    ) if metrics else nullcontext()
    try:
        with timing_context:
            entities_synonym.run_entities_synonym(
                progress_path,
                query_entities=query_entities,
                existing_synonym_map=existing_synonym_map,
                existing_entity_type_map=existing_entity_type_map,
            )
    finally:
        if metrics:
            metrics.set_kv_cache_detail(
                "entities_synonym",
                entities_synonym.get_kv_cache_timing_stats(),
                flush=False,
            )
    return frontend_bundle.export_frontend_bundle(cross_dir, output_path=cross_dir / "frontend_bundle.json")


def run_cross_theme_synonyms_measured(
    theme_bundles: list[dict[str, Any]],
    cross_dir: Path,
    llm_settings: dict[str, Any],
    metrics: PipelineMetrics | None,
    new_paper_ids: set[str] | None = None,
) -> Path:
    if metrics is None:
        return run_cross_theme_synonyms(
            theme_bundles,
            cross_dir,
            llm_settings,
            new_paper_ids=new_paper_ids,
        )
    _add_methods_to_path()
    import synonym_detector  # type: ignore
    from llm_output_utils import metrics_snapshot  # type: ignore

    before = metrics_snapshot()
    stage_id = metrics.begin_stage("cross_theme_synonyms")
    synonym_detector.set_progress_callback(
        lambda snapshot: metrics.update_stage(
            stage_id,
            subtract_counters(snapshot, before),
        )
    )
    try:
        result = run_cross_theme_synonyms(
            theme_bundles,
            cross_dir,
            llm_settings,
            metrics=metrics,
            new_paper_ids=new_paper_ids,
        )
        metrics.finish_stage(stage_id, subtract_counters(metrics_snapshot(), before))
        return result
    except BaseException:
        metrics.finish_stage(
            stage_id,
            subtract_counters(metrics_snapshot(), before),
            status="failed",
        )
        raise
    finally:
        synonym_detector.set_progress_callback(None)


def build_indexes(papers: list[dict[str, Any]], relationships: list[dict[str, Any]], entities: list[dict[str, Any]]) -> dict[str, Any]:
    indexes: dict[str, Any] = {
        "papers_by_top_theme": defaultdict(list),
        "papers_by_research_field": defaultdict(list),
        "papers_by_method_family": defaultdict(list),
        "relationships_by_paper": defaultdict(list),
        "entities_by_paper": defaultdict(list),
        "papers_by_entity": defaultdict(list),
    }

    for paper in papers:
        paper_id = paper.get("paper_id")
        taxonomy = paper.get("taxonomy") or {}
        if not paper_id:
            continue
        if taxonomy.get("top_theme"):
            indexes["papers_by_top_theme"][taxonomy["top_theme"]].append(paper_id)
        if taxonomy.get("research_field"):
            indexes["papers_by_research_field"][taxonomy["research_field"]].append(paper_id)
        if taxonomy.get("method_family"):
            indexes["papers_by_method_family"][taxonomy["method_family"]].append(paper_id)

    for rel in relationships:
        rel_id = rel.get("id")
        for paper_id in rel.get("paper_ids") or []:
            indexes["relationships_by_paper"][paper_id].append(rel_id)

    papers_by_folded_entity: dict[str, dict[str, Any]] = {}
    for entity in entities:
        name = str(entity.get("name") or "").strip()
        if not name:
            continue
        for paper_id in entity.get("paper_ids") or []:
            indexes["entities_by_paper"][paper_id].append(name)
            folded = name.casefold()
            entry = papers_by_folded_entity.setdefault(
                folded,
                {"names": set(), "paper_ids": set()},
            )
            entry["names"].add(name)
            entry["paper_ids"].add(paper_id)

    for entry in papers_by_folded_entity.values():
        names = entry["names"]
        display_name = max(
            names,
            key=lambda value: (
                sum(
                    1
                    for word in re.split(r"[\s_/-]+", value)
                    if word[:1].isupper()
                ),
                sum(1 for char in value if char.isupper()),
                -len(value),
                value,
            ),
        )
        indexes["papers_by_entity"][display_name].extend(entry["paper_ids"])

    return {
        key: {inner_key: sorted(set(values)) for inner_key, values in value.items()}
        for key, value in indexes.items()
    }


def _normalise_dataset_fields(record: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    datasets = out.get("datasets")
    if not isinstance(datasets, list):
        datasets = out.get("dataset")
    if isinstance(datasets, str):
        datasets = [part.strip() for part in re.split(r"\s*\|\s*|,\s*", datasets) if part.strip()]
    if not isinstance(datasets, list):
        datasets = []
    datasets = sorted({str(item).strip() for item in datasets if str(item).strip()})
    out["datasets"] = datasets
    out["dataset"] = datasets
    out["dataset_joined"] = " | ".join(datasets)
    return out


def _normalise_synonym_map(raw_map: Any) -> dict[str, str]:
    if not isinstance(raw_map, dict):
        return {}
    cleaned: dict[str, str] = {}
    lower_to_key: dict[str, str] = {}
    for raw_key, raw_value in raw_map.items():
        key = str(raw_key or "").strip()
        value = str(raw_value or "").strip()
        if not key or not value or key.casefold() == value.casefold():
            continue
        lower = key.casefold()
        existing = lower_to_key.get(lower)
        if existing:
            if len(key) < len(existing):
                cleaned.pop(existing, None)
                cleaned[key] = value
                lower_to_key[lower] = key
            continue
        cleaned[key] = value
        lower_to_key[lower] = key
    return cleaned


def _synonym_entries(synonym_map: dict[str, str]) -> list[dict[str, str]]:
    return [
        {"variant": variant, "canonical": canonical}
        for variant, canonical in sorted(synonym_map.items(), key=lambda item: (item[1].casefold(), item[0].casefold()))
    ]


def _quality_report(
    papers: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    rejected_relationships: list[dict[str, Any]],
    synonym_map: dict[str, str],
) -> dict[str, Any]:
    duplicate_synonym_key_count = len(synonym_map) - len({key.casefold() for key in synonym_map})
    return {
        "paper_count": len(papers),
        "entity_count": len(entities),
        "relationship_count": len(relationships),
        "rejected_relationship_count": len(rejected_relationships),
        "relations_without_paper_id": sum(1 for rel in relationships if not rel.get("paper_ids")),
        "self_loop_count": sum(
            1
            for rel in relationships
            if str(rel.get("source", "")).casefold() == str(rel.get("target", "")).casefold()
        ),
        "orphan_entity_count": sum(1 for entity in entities if int(entity.get("relation_count", 0)) == 0),
        "case_duplicate_synonym_keys": duplicate_synonym_key_count,
    }


def build_unified_bundle(
    academic_bundle_path: Path,
    structured_path: Path,
    cross_bundle_path: Path,
    theme_bundles: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    academic_bundle = json.loads(academic_bundle_path.read_text(encoding="utf-8"))
    structured_records = [_normalise_dataset_fields(record) for record in load_records(structured_path)]
    records_by_id = {
        str(record.get("paper_id") or "").strip(): record
        for record in structured_records
        if str(record.get("paper_id") or "").strip()
    }
    records_by_title = {
        re.sub(r"\s+", " ", str(record.get("title", "")).strip()).lower(): record
        for record in structured_records
    }
    cross_bundle = json.loads(cross_bundle_path.read_text(encoding="utf-8"))

    # Attach AcademicMap taxonomy after cross-theme synonym normalization.
    paper_id_map: dict[str, str] = {}
    for paper in cross_bundle.get("papers") or []:
        original_entity_paper_id = str(paper.get("paper_id", ""))
        entity_paper_id = str(
            paper.get("entity_paper_id") or original_entity_paper_id
        )
        stable_paper_id = str(
            paper.get("academic_paper_id") or paper.get("paper_id") or ""
        ).strip()
        title_key = re.sub(r"\s+", " ", str(paper.get("title", "")).strip()).lower()
        record = records_by_id.get(stable_paper_id) or records_by_title.get(title_key)
        if not record:
            continue
        academic_paper_id = str(record.get("paper_id", ""))
        if original_entity_paper_id and academic_paper_id:
            paper_id_map[original_entity_paper_id] = academic_paper_id
            if entity_paper_id:
                paper_id_map[entity_paper_id] = academic_paper_id
            paper_id_map[academic_paper_id] = academic_paper_id
            paper["entity_paper_id"] = entity_paper_id
            paper["paper_id"] = academic_paper_id
        paper["academic_paper_id"] = academic_paper_id
        normalized_record = _normalise_dataset_fields(record)
        paper["datasets"] = normalized_record.get("datasets", [])
        paper["dataset"] = normalized_record.get("datasets", [])
        paper["dataset_joined"] = normalized_record.get("dataset_joined", "")
        paper["taxonomy"] = {
            "top_theme": record.get("top_theme", ""),
            "research_field": record.get("research_field", ""),
            "method_family": record.get("method_family", ""),
            "method_design": record.get("method_design", ""),
            "taxonomy_path": record.get("taxonomy_path", []),
        }

    for entity in cross_bundle.get("entities") or []:
        entity["paper_ids"] = sorted({paper_id_map.get(pid, pid) for pid in (entity.get("paper_ids") or [])})

    for rel in cross_bundle.get("relationships") or []:
        rel["paper_ids"] = sorted({paper_id_map.get(pid, pid) for pid in (rel.get("paper_ids") or [])})
        rel_top_themes: set[str] = set()
        for pid in rel["paper_ids"]:
            record = next((p for p in cross_bundle.get("papers") or [] if p.get("paper_id") == pid), None)
            taxonomy = (record or {}).get("taxonomy") or {}
            if taxonomy.get("top_theme"):
                rel_top_themes.add(taxonomy["top_theme"])
        rel["top_themes"] = sorted(rel_top_themes)

    synonym_map = _normalise_synonym_map(cross_bundle.get("synonym_map", {}))
    cross_bundle["synonym_map"] = synonym_map
    relationships = cross_bundle.get("relationships", [])
    entities = cross_bundle.get("entities", [])
    papers = [_normalise_dataset_fields(paper) for paper in (cross_bundle.get("papers") or [])]
    rejected_relationships = cross_bundle.get("rejected_relationships", [])
    quality_report = _quality_report(
        papers,
        entities,
        relationships,
        rejected_relationships,
        synonym_map,
    )

    indexes = build_indexes(
        papers,
        relationships,
        entities,
    )

    unified = {
        "meta": {
            "format": "unified_academic_map_bundle_v1",
            "academic_meta": academic_bundle.get("meta", {}),
            "entity_meta": cross_bundle.get("meta", {}),
            "top_theme_count": len(theme_bundles),
            "quality_report": quality_report,
        },
        "taxonomy_tree": academic_bundle.get("taxonomy_tree", {}),
        "taxonomy": academic_bundle.get("taxonomy_tree", {}),
        "classification_graph": academic_bundle.get("graph", {}),
        "method_graph": academic_bundle.get("method_graph", {}),
        "records": structured_records,
        "papers": papers,
        "entities": entities,
        "relations": relationships,
        "relationships": relationships,
        "entity_graph": cross_bundle.get("graph", {}),
        "synonym_map": synonym_map,
        "synonyms": _synonym_entries(synonym_map),
        "quality_report": quality_report,
        "rejected_relationships": rejected_relationships,
        "theme_bundles": {
            bundle.get("_theme_meta", {}).get("top_theme", f"theme_{idx}"): {
                "theme_meta": bundle.get("_theme_meta", {}),
                "meta": bundle.get("meta", {}),
                "papers": [_normalise_dataset_fields(paper) for paper in (bundle.get("papers", []) or [])],
                "entities": bundle.get("entities", []),
                "relations": bundle.get("relationships", []),
                "relationships": bundle.get("relationships", []),
                "graph": bundle.get("graph", {}),
                "synonym_map": _normalise_synonym_map(bundle.get("synonym_map", {})),
                "synonyms": _synonym_entries(_normalise_synonym_map(bundle.get("synonym_map", {}))),
                "quality_report": bundle.get("quality_report", {}),
                "rejected_relationships": bundle.get("rejected_relationships", []),
            }
            for idx, bundle in enumerate(theme_bundles, start=1)
        },
        "indexes": indexes,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(unified, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[unified] wrote {output_path}")
    return output_path
