"""Validate final structured, taxonomy, and graph references."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .metrics import PipelineMetrics, empty_counters
from .settings import _add_academic_to_path


def validate_pipeline_outputs(
    output_path: Path,
    structured_path: Path,
    taxonomy_path: Path,
) -> dict[str, Any]:
    for path in (output_path, structured_path, taxonomy_path):
        if not path.is_file():
            raise ValueError(f"Required result file is missing: {path}")
    bundle = json.loads(output_path.read_text(encoding="utf-8"))
    structured = json.loads(structured_path.read_text(encoding="utf-8"))
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict) or not isinstance(structured, list) or not isinstance(taxonomy, dict):
        raise ValueError("Pipeline result has an invalid JSON root type")

    paper_ids = [str(item.get("paper_id") or "") for item in structured]
    if not all(paper_ids) or len(paper_ids) != len(set(paper_ids)):
        raise ValueError("Structured output contains missing or duplicate paper IDs")
    bundle_papers = bundle.get("papers") or bundle.get("records") or []
    bundle_ids = [str(item.get("paper_id") or "") for item in bundle_papers]
    if not all(bundle_ids) or len(bundle_ids) != len(set(bundle_ids)):
        raise ValueError("Unified bundle contains missing or duplicate paper IDs")
    if set(bundle_ids) != set(paper_ids):
        raise ValueError("Unified bundle and structured output contain different paper IDs")

    valid_paper_ids = set(paper_ids)
    entities = bundle.get("entities") or []
    entity_names = {str(item.get("name") or "") for item in entities}
    relationships = bundle.get("relations") or bundle.get("relationships") or []
    self_loops = 0
    relations_without_papers = 0
    for entity in entities:
        references = {str(item) for item in entity.get("paper_ids") or []}
        if not references.issubset(valid_paper_ids):
            raise ValueError(f"Entity references unknown paper IDs: {sorted(references - valid_paper_ids)}")
    for relation in relationships:
        source = str(relation.get("source") or "")
        target = str(relation.get("target") or "")
        if source not in entity_names or target not in entity_names:
            raise ValueError(f"Relationship endpoint is missing from entities: {source!r} -> {target!r}")
        if source.casefold() == target.casefold():
            self_loops += 1
        references = {str(item) for item in relation.get("paper_ids") or []}
        if not references:
            relations_without_papers += 1
        if not references.issubset(valid_paper_ids):
            raise ValueError(f"Relationship references unknown paper IDs: {sorted(references - valid_paper_ids)}")
    if self_loops or relations_without_papers:
        raise ValueError(
            "Quality gate failed: "
            f"self_loops={self_loops}, relations_without_paper_id={relations_without_papers}"
        )

    for graph_name in ("classification_graph", "method_graph", "entity_graph"):
        graph = bundle.get(graph_name) or {}
        node_ids = [str(node.get("id") or "") for node in graph.get("nodes") or []]
        if not all(node_ids) or len(node_ids) != len(set(node_ids)):
            raise ValueError(f"{graph_name} contains missing or duplicate node IDs")
        node_id_set = set(node_ids)
        for edge in graph.get("edges") or []:
            source = str(edge.get("from") or "")
            target = str(edge.get("to") or "")
            if source not in node_id_set or target not in node_id_set:
                raise ValueError(
                    f"{graph_name} edge references a missing node: {source!r} -> {target!r}"
                )

    _add_academic_to_path()
    from src.incremental_jobs import _case_duplicate_paths  # type: ignore

    duplicates = _case_duplicate_paths(bundle)
    if duplicates:
        raise ValueError(f"Case-insensitive duplicate JSON keys found: {duplicates[:3]}")
    return {
        "papers": len(bundle_papers),
        "entities": len(entities),
        "relationships": len(relationships),
        "self_loops": 0,
        "relations_without_paper_id": 0,
        "case_duplicate_keys": 0,
    }


def run_quality_validation(
    metrics: PipelineMetrics | None,
    output_path: Path,
    structured_path: Path,
    taxonomy_path: Path,
) -> dict[str, Any]:
    stage_id = metrics.begin_stage("quality_validation", "pipeline") if metrics else ""
    try:
        report = validate_pipeline_outputs(output_path, structured_path, taxonomy_path)
        if metrics:
            metrics.finish_stage(stage_id, empty_counters(), details=report)
        return report
    except Exception:
        if metrics:
            metrics.finish_stage(stage_id, empty_counters(), status="failed")
        raise
