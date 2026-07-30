"""Post-extraction correction, comparison bundles, and publication selection."""

from __future__ import annotations

import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .bundle_stage import (
    _normalise_synonym_map,
    _quality_report,
    _synonym_entries,
    build_unified_bundle,
)
from .metrics import PipelineMetrics, subtract_counters
from .settings import _add_methods_to_path
from .theme_stage import write_json


def rebuild_constrained_theme_views(output_path: Path) -> None:
    bundle = json.loads(output_path.read_text(encoding="utf-8"))
    papers = bundle.get("papers") or []
    entities = bundle.get("entities") or []
    relationships = bundle.get("relationships") or bundle.get("relations") or []
    rejected = bundle.get("rejected_relationships") or []
    themes = sorted(
        {
            str((paper.get("taxonomy") or {}).get("top_theme") or "")
            for paper in papers
            if str((paper.get("taxonomy") or {}).get("top_theme") or "")
        },
        key=str.casefold,
    )
    theme_views: dict[str, Any] = {}
    for theme in themes:
        theme_papers = [
            paper
            for paper in papers
            if str((paper.get("taxonomy") or {}).get("top_theme") or "") == theme
        ]
        paper_ids = {str(paper.get("paper_id") or "") for paper in theme_papers}
        theme_relationships = [
            relation
            for relation in relationships
            if paper_ids & {str(value) for value in relation.get("paper_ids") or []}
        ]
        endpoint_names = {
            str(relation.get("source") or "") for relation in theme_relationships
        } | {str(relation.get("target") or "") for relation in theme_relationships}
        theme_entities = [
            entity
            for entity in entities
            if paper_ids & {str(value) for value in entity.get("paper_ids") or []}
            or str(entity.get("name") or "") in endpoint_names
        ]
        theme_rejected = [
            relation
            for relation in rejected
            if paper_ids
            & {
                str(value)
                for value in (
                    relation.get("paper_ids")
                    or ([relation.get("paper_id")] if relation.get("paper_id") else [])
                )
            }
        ]
        theme_synonyms: dict[str, str] = {}
        for entity in theme_entities:
            canonical = str(entity.get("name") or "")
            for alias in entity.get("aliases") or []:
                if str(alias) and str(alias) != canonical:
                    theme_synonyms[str(alias)] = canonical
        theme_synonyms = _normalise_synonym_map(theme_synonyms)
        graph = {
            "nodes": [
                {
                    "id": entity["name"],
                    "canonical_id": entity.get("id"),
                    "label": entity["name"],
                    "group": entity.get("type", "Entity"),
                    "meta": entity,
                }
                for entity in theme_entities
                if str(entity.get("name") or "") in endpoint_names
            ],
            "edges": [
                {
                    "id": relation.get("id"),
                    "from": relation.get("source"),
                    "to": relation.get("target"),
                    "from_id": relation.get("source_id"),
                    "to_id": relation.get("target_id"),
                    "label": relation.get("relation_label"),
                    "title": relation.get("relation_label"),
                    "meta": relation,
                }
                for relation in theme_relationships
            ],
        }
        theme_views[theme] = {
            "theme_meta": {"top_theme": theme},
            "meta": {
                "paper_count": len(theme_papers),
                "entity_count": len(theme_entities),
                "relationship_count": len(theme_relationships),
                "format": "constrained_theme_view_v1",
            },
            "papers": theme_papers,
            "entities": theme_entities,
            "relations": theme_relationships,
            "relationships": theme_relationships,
            "graph": graph,
            "synonym_map": theme_synonyms,
            "synonyms": _synonym_entries(theme_synonyms),
            "quality_report": _quality_report(
                theme_papers,
                theme_entities,
                theme_relationships,
                theme_rejected,
                theme_synonyms,
            ),
            "rejected_relationships": theme_rejected,
        }
    bundle["theme_bundles"] = theme_views
    bundle.setdefault("meta", {})["top_theme_count"] = len(theme_views)
    write_json(output_path, bundle)


def run_constraint_outputs(
    *,
    run_root: Path,
    structured_path: Path,
    academic_bundle_path: Path,
    baseline_cross_bundle_path: Path,
    baseline_theme_bundles: list[dict[str, Any]],
    output_path: Path,
    llm_settings: dict[str, Any],
    constraint_config: Any,
    metrics: PipelineMetrics | None,
    new_paper_ids: set[str] | None = None,
    affected_themes: set[str] | None = None,
) -> Any:
    _add_methods_to_path()
    from kg_constraints import run_constraint_pipeline  # type: ignore

    constraint_dir = output_path.parent / "constraints"
    if constraint_config.constraint_mode == "off":
        for name in (
            "constraint_report.json",
            "schema_candidates.json",
            "schema_observations.json",
            "schema_sidecar_request.json",
            "review_queue.json",
            "structure_audit.json",
            "candidate_cross_bundle.json",
            "baseline_unified_bundle.json",
            "candidate_unified_bundle.json",
            "progress.constrained.json",
            "raw_progress.json",
            "incremental_delta_progress.json",
            "entity_retrieval_index.json",
        ):
            (constraint_dir / name).unlink(missing_ok=True)
        for name in ("_baseline", "_candidate"):
            shutil.rmtree(constraint_dir / name, ignore_errors=True)
        return run_constraint_pipeline(
            run_root=run_root,
            structured_path=structured_path,
            baseline_cross_bundle_path=baseline_cross_bundle_path,
            output_dir=constraint_dir,
            config=constraint_config,
            llm_settings=llm_settings,
            new_paper_ids=new_paper_ids,
            affected_themes=affected_themes,
        )

    from llm_output_utils import metrics_snapshot  # type: ignore

    stage_id = (
        metrics.begin_stage("constraint_pipeline", constraint_config.pipeline_profile)
        if metrics
        else ""
    )
    before = metrics_snapshot()
    print(
        "[constraint] start "
        f"mode={constraint_config.constraint_mode} "
        f"profile={constraint_config.pipeline_profile}",
        flush=True,
    )
    timer = (
        metrics.timed_stage(
            "constraint_pipeline",
            metadata={
                "mode": constraint_config.constraint_mode,
                "profile": constraint_config.pipeline_profile,
            },
        )
        if metrics
        else nullcontext()
    )
    try:
        with timer:
            result = run_constraint_pipeline(
                run_root=run_root,
                structured_path=structured_path,
                baseline_cross_bundle_path=baseline_cross_bundle_path,
                output_dir=constraint_dir,
                config=constraint_config,
                llm_settings=llm_settings,
                release_id=str(metrics.payload.get("run_id") or "") if metrics else "",
                timing_provider=metrics.timed_stage if metrics else None,
                new_paper_ids=new_paper_ids,
                affected_themes=affected_themes,
            )
        baseline_dir = constraint_dir / "_baseline"
        candidate_dir = constraint_dir / "_candidate"
        baseline_dir.mkdir(parents=True, exist_ok=True)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        baseline_snapshot = baseline_dir / "unified_academic_map_bundle.json"
        build_unified_bundle(
            academic_bundle_path,
            structured_path,
            baseline_cross_bundle_path,
            baseline_theme_bundles,
            baseline_snapshot,
        )
        baseline_unified = constraint_dir / "baseline_unified_bundle.json"
        shutil.copy2(baseline_snapshot, baseline_unified)
        candidate_snapshot = candidate_dir / "unified_academic_map_bundle.json"
        build_unified_bundle(
            academic_bundle_path,
            structured_path,
            result.candidate_cross_bundle_path,
            [],
            candidate_snapshot,
        )
        rebuild_constrained_theme_views(candidate_snapshot)
        candidate_unified = constraint_dir / "candidate_unified_bundle.json"
        shutil.copy2(candidate_snapshot, candidate_unified)
        shutil.copy2(
            result.candidate_cross_bundle_path,
            candidate_dir / "cross_theme_bundle.json",
        )
        if result.report_path and result.report_path.is_file():
            report = json.loads(result.report_path.read_text(encoding="utf-8"))
            report["baseline_unified_bundle"] = str(baseline_unified)
            report["candidate_unified_bundle"] = str(candidate_unified)
            write_json(result.report_path, report)
    except BaseException:
        if metrics:
            metrics.finish_stage(
                stage_id,
                subtract_counters(metrics_snapshot(), before),
                status="failed",
            )
        print(
            "[constraint] failed "
            f"mode={constraint_config.constraint_mode} "
            f"profile={constraint_config.pipeline_profile}",
            flush=True,
        )
        raise
    if metrics:
        metrics.finish_stage(stage_id, subtract_counters(metrics_snapshot(), before))
    print(
        "[constraint] completed "
        f"mode={constraint_config.constraint_mode} "
        f"profile={constraint_config.pipeline_profile}",
        flush=True,
    )
    return result


def constraint_publication_inputs(
    constraint_mode: str,
    baseline_cross_bundle: Path,
    constrained_cross_bundle: Path,
    baseline_theme_bundles: list[dict[str, Any]],
) -> tuple[Path, list[dict[str, Any]]]:
    if constraint_mode == "enforce":
        return constrained_cross_bundle, []
    if constraint_mode in {"off", "shadow"}:
        return baseline_cross_bundle, baseline_theme_bundles
    raise ValueError(f"Unsupported constraint mode: {constraint_mode}")


__all__ = [
    "constraint_publication_inputs",
    "rebuild_constrained_theme_views",
    "run_constraint_outputs",
]
