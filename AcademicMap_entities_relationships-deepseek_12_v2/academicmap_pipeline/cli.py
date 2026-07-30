"""Command-line orchestration for full and incremental runs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .academic_stage import run_academic_incremental_build, run_academic_map_build
from .bundle_stage import (
    build_unified_bundle,
    load_theme_frontend_bundles,
    run_cross_theme_synonyms_measured,
)
from .constraint_stage import (
    constraint_publication_inputs,
    rebuild_constrained_theme_views,
    run_constraint_outputs,
)
from .metrics import PipelineMetrics, empty_counters
from .quality import run_quality_validation
from .versioning import write_release_manifest
from .settings import (
    DEFAULT_ACADEMIC_BUNDLE,
    DEFAULT_CACHE,
    DEFAULT_CONSTRAINT_CONFIG,
    DEFAULT_CSV,
    DEFAULT_GRAPH,
    DEFAULT_LLM_CONFIG,
    DEFAULT_OUTPUT,
    DEFAULT_PLOT,
    DEFAULT_RAW_DIR,
    DEFAULT_RUN_ROOT,
    DEFAULT_STRUCTURED,
    DEFAULT_TAXONOMY,
    _add_methods_to_path,
    load_academic_llm_settings,
)
from .theme_stage import load_records, run_themes_parallel, write_theme_inputs


def run_incremental_update(
    *,
    incremental_raw_dir: Path,
    structured_path: Path,
    academic_bundle_path: Path,
    llm_config_path: Path,
    taxonomy_path: Path,
    graph_path: Path,
    csv_path: Path,
    plot_path: Path,
    run_root: Path,
    output_path: Path,
    llm_settings: dict[str, Any],
    metrics: PipelineMetrics | None = None,
    paper_workers: int = 4,
    default_year: int = 2025,
    max_papers: int | None = None,
    constraint_config: Any = None,
) -> None:
    academic_context = metrics.timed_stage(
        "academic_map",
        metadata={"mode": "incremental"},
    ) if metrics else nullcontext()
    with academic_context:
        records, new_records, affected_themes, academic_metrics = run_academic_incremental_build(
            incremental_raw_dir=incremental_raw_dir,
            structured_path=structured_path,
            academic_bundle_path=academic_bundle_path,
            llm_config_path=llm_config_path,
            taxonomy_path=taxonomy_path,
            graph_path=graph_path,
            csv_path=csv_path,
            plot_path=plot_path,
            default_year=default_year,
            max_papers=max_papers,
            metrics=metrics,
        )
    if not new_records:
        return
    new_paper_ids = {
        str(record.get("paper_id") or "").strip()
        for record in new_records
        if str(record.get("paper_id") or "").strip()
    }
    invalid_new_records = [
        record
        for record in new_records
        if not str(record.get("paper_id") or "").strip()
        or not str(record.get("title") or "").strip()
        or not str(record.get("top_theme") or "").strip()
    ]
    if invalid_new_records:
        raise ValueError(
            "Incremental AcademicMap output contains a new paper without "
            "paper_id, title, or top_theme"
        )
    affected_themes = set(affected_themes or set()) | {
        str(record.get("top_theme") or "").strip()
        for record in new_records
        if str(record.get("top_theme") or "").strip()
    }
    if not run_root.exists():
        raise FileNotFoundError(
            f"incremental entity update needs existing top_theme runs: {run_root}. "
            "Run the full pipeline once before incremental updates."
        )

    theme_dirs = write_theme_inputs(records, run_root)
    print(f"[prepare-incremental] refreshed {len(theme_dirs)} top_theme input directories under {run_root}")

    run_themes_parallel(
        run_root,
        structured_path,
        llm_settings,
        paper_workers=paper_workers,
        metrics=metrics,
        affected_themes=affected_themes,
        new_paper_ids=new_paper_ids,
    )
    theme_bundles = load_theme_frontend_bundles(run_root)
    cross_bundle_path = run_cross_theme_synonyms_measured(
        theme_bundles,
        run_root / "_cross_theme",
        llm_settings,
        metrics,
        new_paper_ids=new_paper_ids,
    )
    if constraint_config is None:
        _add_methods_to_path()
        from kg_constraints import load_constraint_config  # type: ignore

        constraint_config = load_constraint_config(
            DEFAULT_CONSTRAINT_CONFIG,
            constraint_mode="off",
            schema_discovery_mode="off",
            pipeline_profile="baseline",
        )
    constraint_result = run_constraint_outputs(
        run_root=run_root,
        structured_path=structured_path,
        academic_bundle_path=academic_bundle_path,
        baseline_cross_bundle_path=cross_bundle_path,
        baseline_theme_bundles=theme_bundles,
        output_path=output_path,
        llm_settings=llm_settings,
        constraint_config=constraint_config,
        metrics=metrics,
        new_paper_ids=new_paper_ids,
        affected_themes=affected_themes,
    )
    official_cross_bundle, official_theme_bundles = constraint_publication_inputs(
        constraint_config.constraint_mode,
        cross_bundle_path,
        constraint_result.candidate_cross_bundle_path,
        theme_bundles,
    )
    bundle_stage = metrics.begin_stage("bundle_build") if metrics else ""
    started = time.perf_counter()
    try:
        bundle_context = metrics.timed_stage(
            "bundle_assembly",
            metadata={"mode": "incremental"},
        ) if metrics else nullcontext()
        with bundle_context:
            build_unified_bundle(
                academic_bundle_path,
                structured_path,
                official_cross_bundle,
                official_theme_bundles,
                output_path,
            )
            if constraint_config.constraint_mode == "enforce":
                rebuild_constrained_theme_views(output_path)
        if metrics:
            metrics.finish_stage(
                bundle_stage,
                empty_counters(),
                details={"local_elapsed_seconds": time.perf_counter() - started},
            )
    except BaseException:
        if metrics:
            metrics.finish_stage(bundle_stage, empty_counters(), status="failed")
        raise
    run_quality_validation(metrics, output_path, structured_path, taxonomy_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the top_theme unified AcademicMap pipeline")
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR), help="Raw paper directory used by AcademicMap")
    parser.add_argument("--structured", default=str(DEFAULT_STRUCTURED), help="AcademicMap structured_output.json")
    parser.add_argument("--academic-bundle", default=str(DEFAULT_ACADEMIC_BUNDLE), help="AcademicMap academic_map_bundle.json")
    parser.add_argument("--llm-config", default=str(DEFAULT_LLM_CONFIG), help="AcademicMap llm_config.json used by every LLM step")
    parser.add_argument("--taxonomy-path", default=str(DEFAULT_TAXONOMY), help="AcademicMap taxonomy tree output")
    parser.add_argument("--graph-path", default=str(DEFAULT_GRAPH), help="AcademicMap classification graph output")
    parser.add_argument("--csv-path", default=str(DEFAULT_CSV), help="AcademicMap CSV output")
    parser.add_argument("--plot-path", default=str(DEFAULT_PLOT), help="AcademicMap trend plot output")
    parser.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT), help="Top-theme run root")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Unified frontend bundle output path")
    parser.add_argument("--incremental-raw-dir", default="", help="Raw paper directory containing only newly added papers")
    parser.add_argument("--default-year", type=int, default=2025, help="Fallback year when new raw filenames do not contain a year")
    parser.add_argument("--skip-academic-build", action="store_true", help="Reuse existing AcademicMap structured/bundle outputs")
    parser.add_argument("--academic-resume", action="store_true", help="Pass --resume to AcademicMap classification build")
    parser.add_argument("--max-papers", type=int, default=None, help="Debug mode: pass first N papers through AcademicMap build")
    parser.add_argument("--prepare-only", action="store_true", help="Only create top_theme input directories")
    parser.add_argument("--keep-run-root", action="store_true", help="Keep existing top-theme run directory instead of clearing it before this run")
    parser.add_argument("--skip-existing", action="store_true", help="Skip theme extraction when frontend bundle exists")
    parser.add_argument("--rerun-existing", action="store_true", help="Rerun theme extraction even if outputs exist")
    parser.add_argument(
        "--paper-workers",
        type=int,
        default=int(os.environ.get("ACADEMICMAP_PAPER_WORKERS", "4")),
        help="Independent paper relationship extraction processes",
    )
    parser.add_argument(
        "--pair-concurrency-min",
        type=int,
        default=int(os.environ.get("ACADEMICMAP_PAIR_CONCURRENCY_MIN", "4")),
        help="Initial/minimum synonym pair request concurrency",
    )
    parser.add_argument(
        "--pair-concurrency-max",
        type=int,
        default=int(os.environ.get("ACADEMICMAP_PAIR_CONCURRENCY_MAX", "8")),
        help="Maximum synonym pair request concurrency",
    )
    parser.add_argument("--synonym-cache", default=str(DEFAULT_CACHE), help="Persistent synonym decision SQLite path")
    parser.add_argument(
        "--synonym-cache-mode",
        choices=["use", "refresh", "off"],
        default=os.environ.get("ACADEMICMAP_SYNONYM_CACHE_MODE", "use"),
        help="Persistent synonym cache policy",
    )
    parser.add_argument("--metrics-path", default="", help="Pipeline performance metrics JSON path")
    parser.add_argument(
        "--pipeline-profile",
        choices=["baseline", "synonym_only", "relation_only", "rules", "full"],
        default=os.environ.get("ACADEMICMAP_PIPELINE_PROFILE") or None,
        help="Ablation profile applied to the shared post-extraction inputs",
    )
    parser.add_argument(
        "--constraint-mode",
        choices=["off", "shadow", "enforce"],
        default=os.environ.get("ACADEMICMAP_CONSTRAINT_MODE") or None,
        help="Publish baseline, preview candidate, or enforce the candidate graph",
    )
    parser.add_argument(
        "--constraint-config",
        default=str(DEFAULT_CONSTRAINT_CONFIG),
        help="Post-extraction correction configuration YAML",
    )
    parser.add_argument(
        "--schema-discovery-mode",
        choices=["off", "local", "llm"],
        default=os.environ.get("ACADEMICMAP_SCHEMA_DISCOVERY_MODE") or None,
        help="Offline schema sidecar request mode",
    )
    return parser.parse_args()


def _run_pipeline(args: argparse.Namespace, metrics: PipelineMetrics) -> None:
    raw_dir = Path(args.raw_dir).resolve()
    structured = Path(args.structured).resolve()
    academic_bundle = Path(args.academic_bundle).resolve()
    llm_config = Path(args.llm_config).resolve()
    taxonomy_path = Path(args.taxonomy_path).resolve()
    graph_path = Path(args.graph_path).resolve()
    csv_path = Path(args.csv_path).resolve()
    plot_path = Path(args.plot_path).resolve()
    run_root = Path(args.run_root).resolve()
    output = Path(args.output).resolve()
    llm_settings = load_academic_llm_settings(llm_config)
    llm_settings.update(
        {
            "paper_workers": max(1, int(args.paper_workers)),
            "pair_concurrency_min": max(1, int(args.pair_concurrency_min)),
            "pair_concurrency_max": max(1, int(args.pair_concurrency_max)),
            "synonym_cache": str(Path(args.synonym_cache).resolve()),
            "synonym_cache_mode": args.synonym_cache_mode,
            "pipeline_profile": args.pipeline_profile,
        }
    )
    constraint_config = getattr(args, "_resolved_constraint_config", None)
    if constraint_config is None:
        _add_methods_to_path()
        from kg_constraints import load_constraint_config  # type: ignore

        constraint_config = load_constraint_config(
            args.constraint_config,
            constraint_mode=args.constraint_mode,
            schema_discovery_mode=args.schema_discovery_mode,
            pipeline_profile=args.pipeline_profile,
        )
    llm_settings["pipeline_profile"] = constraint_config.pipeline_profile
    if llm_settings["pair_concurrency_max"] < llm_settings["pair_concurrency_min"]:
        raise ValueError("pair-concurrency-max must be greater than or equal to pair-concurrency-min")
    if str(args.incremental_raw_dir or "").strip():
        _add_methods_to_path()
        import synonym_detector  # type: ignore

        synonym_detector.clear_runtime_decisions()
        incremental_raw_dir = Path(args.incremental_raw_dir).resolve()
        print(f"[mode] incremental update from {incremental_raw_dir}")
        run_incremental_update(
            incremental_raw_dir=incremental_raw_dir,
            structured_path=structured,
            academic_bundle_path=academic_bundle,
            llm_config_path=llm_config,
            taxonomy_path=taxonomy_path,
            graph_path=graph_path,
            csv_path=csv_path,
            plot_path=plot_path,
            run_root=run_root,
            output_path=output,
            llm_settings=llm_settings,
            metrics=metrics,
            paper_workers=llm_settings["paper_workers"],
            default_year=args.default_year,
            max_papers=args.max_papers,
            constraint_config=constraint_config,
        )
        write_release_manifest(
            output.parent / "release_manifest.json",
            Path(__file__).resolve().parents[1],
            config_path=args.constraint_config,
            model_name=llm_settings.get("model", ""),
            embedding_model_name=llm_settings.get("embedding_model", ""),
        )
        return

    if not args.skip_academic_build:
        academic_metrics_path = metrics.path.with_name("academic_metrics.json")
        academic_stage_ids: dict[str, str] = {}
        academic_finished: set[str] = set()

        def sync_academic_metrics(payload: dict[str, Any]) -> None:
            for stage in payload.get("stages") or []:
                name = str(stage.get("name") or "")
                if not name or name in academic_finished:
                    continue
                stage_id = academic_stage_ids.get(name)
                if stage_id is None:
                    stage_id = metrics.begin_stage(name)
                    academic_stage_ids[name] = stage_id
                counters = stage.get("counters") or {}
                details = stage.get("details") or {}
                if stage.get("status") == "completed":
                    metrics.finish_stage(stage_id, counters, details=details)
                    academic_finished.add(name)
                else:
                    metrics.update_stage(stage_id, counters, details=details)

        with metrics.timed_stage("academic_map", metadata={"mode": "full"}):
            run_academic_map_build(
                raw_dir=raw_dir,
                structured_path=structured,
                academic_bundle_path=academic_bundle,
                llm_config_path=llm_config,
                taxonomy_path=taxonomy_path,
                graph_path=graph_path,
                csv_path=csv_path,
                plot_path=plot_path,
                max_papers=args.max_papers,
                resume=args.academic_resume,
                metrics_path=academic_metrics_path,
                metrics_callback=sync_academic_metrics,
            )
        if academic_metrics_path.is_file():
            academic_metrics = json.loads(academic_metrics_path.read_text(encoding="utf-8"))
            sync_academic_metrics(academic_metrics)
    else:
        print("[academic] skipped; reusing existing structured output and AcademicMap bundle")

    if run_root.exists() and not args.keep_run_root:
        if run_root in metrics.path.parents:
            preserved_name = metrics.path.relative_to(run_root).parts[0]
            for child in run_root.iterdir():
                if child.name == preserved_name:
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        else:
            shutil.rmtree(run_root)

    records = load_records(structured)
    theme_dirs = write_theme_inputs(records, run_root)
    print(f"[prepare] wrote {len(theme_dirs)} top_theme input directories under {run_root}")
    if args.prepare_only:
        return

    _add_methods_to_path()
    import synonym_detector  # type: ignore

    synonym_detector.clear_runtime_decisions()
    print(
        "[llm] provider={provider} model={model} embedding_model={embedding_model} base_url={base_url}".format(
            provider=llm_settings["provider"],
            model=llm_settings["model"],
            embedding_model=llm_settings["embedding_model"],
            base_url=llm_settings["base_url"] or "default",
        )
    )
    run_themes_parallel(
        run_root,
        structured,
        llm_settings,
        paper_workers=llm_settings["paper_workers"],
        metrics=metrics,
        skip_existing=args.skip_existing and not args.rerun_existing,
    )
    theme_bundles = load_theme_frontend_bundles(run_root)
    cross_bundle_path = run_cross_theme_synonyms_measured(
        theme_bundles,
        run_root / "_cross_theme",
        llm_settings,
        metrics,
    )
    constraint_result = run_constraint_outputs(
        run_root=run_root,
        structured_path=structured,
        academic_bundle_path=academic_bundle,
        baseline_cross_bundle_path=cross_bundle_path,
        baseline_theme_bundles=theme_bundles,
        output_path=output,
        llm_settings=llm_settings,
        constraint_config=constraint_config,
        metrics=metrics,
    )
    official_cross_bundle, official_theme_bundles = constraint_publication_inputs(
        constraint_config.constraint_mode,
        cross_bundle_path,
        constraint_result.candidate_cross_bundle_path,
        theme_bundles,
    )
    bundle_stage = metrics.begin_stage("bundle_build")
    try:
        with metrics.timed_stage("bundle_assembly", metadata={"mode": "full"}):
            build_unified_bundle(
                academic_bundle,
                structured,
                official_cross_bundle,
                official_theme_bundles,
                output,
            )
            if constraint_config.constraint_mode == "enforce":
                rebuild_constrained_theme_views(output)
        metrics.finish_stage(bundle_stage, empty_counters())
    except BaseException:
        metrics.finish_stage(bundle_stage, empty_counters(), status="failed")
        raise
    run_quality_validation(metrics, output, structured, taxonomy_path)
    write_release_manifest(
        output.parent / "release_manifest.json",
        Path(__file__).resolve().parents[1],
        config_path=args.constraint_config,
        model_name=llm_settings.get("model", ""),
        embedding_model_name=llm_settings.get("embedding_model", ""),
    )


def main() -> None:
    pipeline_started = time.perf_counter()
    args = parse_args()
    _add_methods_to_path()
    from kg_constraints import load_constraint_config  # type: ignore

    resolved_constraint_config = load_constraint_config(
        args.constraint_config,
        constraint_mode=args.constraint_mode,
        schema_discovery_mode=args.schema_discovery_mode,
        pipeline_profile=args.pipeline_profile,
    )
    args._resolved_constraint_config = resolved_constraint_config
    args.pipeline_profile = resolved_constraint_config.pipeline_profile
    args.constraint_mode = resolved_constraint_config.constraint_mode
    args.schema_discovery_mode = resolved_constraint_config.schema_discovery_mode
    run_root = Path(args.run_root).resolve()
    metrics_path = Path(args.metrics_path).resolve() if args.metrics_path else run_root / "_metrics" / "pipeline_metrics.json"
    mode = "incremental" if str(args.incremental_raw_dir or "").strip() else "full"
    metrics = PipelineMetrics(
        metrics_path,
        mode=mode,
        config={
            "model": load_academic_llm_settings(Path(args.llm_config).resolve())["model"],
            "paper_workers": max(1, int(args.paper_workers)),
            "pair_concurrency_min": max(1, int(args.pair_concurrency_min)),
            "pair_concurrency_max": max(1, int(args.pair_concurrency_max)),
            "cache_mode": args.synonym_cache_mode,
            "pipeline_profile": args.pipeline_profile,
            "constraint_mode": args.constraint_mode,
            "schema_discovery_mode": args.schema_discovery_mode,
        },
        started_counter=pipeline_started,
    )
    status = "completed"
    error = ""
    pending_error: BaseException | None = None
    try:
        _run_pipeline(args, metrics)
    except KeyboardInterrupt as exc:
        status = "cancelled"
        error = "KeyboardInterrupt: Interrupted"
        pending_error = exc
        raise
    except BaseException as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {str(exc)}"
        pending_error = exc
        raise
    finally:
        try:
            metrics.finish(status, error)
        except Exception as metrics_exc:
            if pending_error is None:
                raise
            print(
                f"[TIMER WARNING] 最终计时报告写入失败: "
                f"{type(metrics_exc).__name__}: {metrics_exc}",
                file=sys.stderr,
                flush=True,
            )
