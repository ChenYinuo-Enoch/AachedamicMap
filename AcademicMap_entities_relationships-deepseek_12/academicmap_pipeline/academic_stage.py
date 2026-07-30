"""Build or incrementally update AcademicMap classification outputs."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .metrics import PipelineMetrics
from .settings import ACADEMIC_DIR, _add_academic_to_path, _load_key_value_file
from .theme_stage import _normalise_title, load_records, write_json


def run_academic_map_build(
    *,
    raw_dir: Path,
    structured_path: Path,
    academic_bundle_path: Path,
    llm_config_path: Path,
    taxonomy_path: Path,
    graph_path: Path,
    csv_path: Path,
    plot_path: Path,
    max_papers: int | None = None,
    resume: bool = False,
    metrics_path: Path | None = None,
    metrics_callback: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Run AcademicMap classification from raw papers before entity extraction."""
    cmd = [
        sys.executable,
        "-m",
        "src.main",
        "--raw-dir",
        str(raw_dir),
        "--processed-path",
        str(structured_path),
        "--taxonomy-path",
        str(taxonomy_path),
        "--graph-path",
        str(graph_path),
        "--bundle-path",
        str(academic_bundle_path),
        "--csv-path",
        str(csv_path),
        "--plot-path",
        str(plot_path),
        "--llm-config",
        str(llm_config_path),
    ]
    if max_papers is not None:
        cmd.extend(["--max-papers", str(max_papers)])
    if resume:
        cmd.append("--resume")
    if metrics_path is not None:
        cmd.extend(["--metrics-path", str(metrics_path)])

    print("[academic] rebuilding classification from raw papers")
    print("[academic] " + " ".join(cmd))
    process = subprocess.Popen(cmd, cwd=ACADEMIC_DIR)
    last_metrics_mtime = -1

    def sync_metrics() -> None:
        nonlocal last_metrics_mtime
        if metrics_callback is None or metrics_path is None or not metrics_path.is_file():
            return
        mtime = metrics_path.stat().st_mtime_ns
        if mtime == last_metrics_mtime:
            return
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        last_metrics_mtime = mtime
        metrics_callback(payload)

    while process.poll() is None:
        sync_metrics()
        time.sleep(0.5)
    sync_metrics()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, cmd)


def build_academic_runtime_config(llm_config_path: Path):
    _add_academic_to_path()
    from src.extractor import OllamaConfig, OpenAIConfig  # type: ignore

    cfg = json.loads(llm_config_path.read_text(encoding="utf-8")) if llm_config_path.is_file() else {}
    if not isinstance(cfg, dict):
        raise ValueError(f"LLM config must be a JSON object: {llm_config_path}")

    provider = str(cfg.get("provider") or "openai").strip().lower()
    timeout = int(cfg.get("timeout") or 240)
    if provider == "ollama":
        base_url = str(cfg.get("base_url") or "http://localhost:11434").strip()
        if base_url.rstrip("/").endswith("/v1"):
            base_url = base_url.rstrip("/")[:-3].rstrip("/")
        return provider, OllamaConfig(
            model=str(cfg.get("model") or "llama3.1"),
            base_url=base_url,
            timeout=timeout,
        )

    api_key = str(cfg.get("api_key") or "").strip()
    base_url = str(cfg.get("base_url") or "").strip()
    api_key_file = str(cfg.get("api_key_file") or "").strip()
    if api_key_file:
        key_path = Path(api_key_file)
        if not key_path.is_absolute():
            key_path = llm_config_path.parent / key_path
        key_values = _load_key_value_file(key_path)
        api_key = api_key or key_values.get("OPENAI_API_KEY", "") or key_values.get("API_KEY", "")
        base_url = base_url or key_values.get("OPENAI_BASE_URL", "")

    return provider, OpenAIConfig(
        model=str(cfg.get("model") or "deepseek-v4-pro"),
        timeout=timeout,
        api_key=api_key or None,
        base_url=base_url or None,
    )


def _theme_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        theme = str(record.get("top_theme") or "other ai research")
        counts[theme] = counts.get(theme, 0) + 1
    return counts


def save_academic_outputs(
    *,
    enriched_records: list[dict[str, Any]],
    taxonomy_tree: dict[str, Any],
    vis_graph: dict[str, Any],
    method_vis_graph: dict[str, Any],
    provider: str,
    model: str,
    raw_dir: Path,
    structured_path: Path,
    taxonomy_path: Path,
    graph_path: Path,
    academic_bundle_path: Path,
    csv_path: Path,
    plot_path: Path,
    incremental_meta: dict[str, Any] | None = None,
) -> None:
    _add_academic_to_path()
    from src.analyzer import build_dataframe, plot_trends, save_research_database_csv  # type: ignore

    write_json(structured_path, enriched_records)
    write_json(taxonomy_path, taxonomy_tree)
    write_json(graph_path, vis_graph)

    df = build_dataframe(enriched_records)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    save_research_database_csv(df, str(csv_path))
    plot_trends(df, str(plot_path))

    theme_counts = _theme_counts(enriched_records)
    bundle = {
        "meta": {
            "built_at": datetime.now().isoformat(timespec="seconds"),
            "provider": provider,
            "model": model,
            "paper_count": len(enriched_records),
            "theme_count": len(theme_counts),
            "themes": sorted(theme_counts.items(), key=lambda pair: (-pair[1], pair[0].lower())),
            "raw_dir": str(raw_dir),
            "incremental": incremental_meta or {},
        },
        "graph": vis_graph,
        "method_graph": method_vis_graph,
        "taxonomy_tree": taxonomy_tree,
        "records": enriched_records,
    }
    write_json(academic_bundle_path, bundle)


def run_academic_incremental_build(
    *,
    incremental_raw_dir: Path,
    structured_path: Path,
    academic_bundle_path: Path,
    llm_config_path: Path,
    taxonomy_path: Path,
    graph_path: Path,
    csv_path: Path,
    plot_path: Path,
    default_year: int = 2025,
    max_papers: int | None = None,
    metrics: PipelineMetrics | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str], dict[str, Any]]:
    _add_academic_to_path()
    from src.extractor import (  # type: ignore
        extract_structured_records,
        format_token_usage,
        metrics_delta as academic_metrics_delta,
        metrics_snapshot as academic_metrics_snapshot,
    )
    from src.io_utils import load_raw_papers  # type: ignore
    from src.taxonomy_builder import build_incremental_outputs  # type: ignore

    if not structured_path.is_file():
        raise FileNotFoundError(
            f"incremental mode needs an existing structured output first: {structured_path}"
        )

    existing_records = load_records(structured_path)
    existing_ids = {str(record.get("paper_id")) for record in existing_records}
    existing_titles = {_normalise_title(record.get("title", "")) for record in existing_records}

    raw_papers = load_raw_papers(str(incremental_raw_dir), default_year=default_year)
    raw_papers = sorted(raw_papers, key=lambda item: (int(item.get("year", default_year)), str(item.get("paper_id", ""))))
    if max_papers is not None:
        raw_papers = raw_papers[:max_papers]

    new_papers: list[dict[str, Any]] = []
    skipped: list[str] = []
    for paper in raw_papers:
        paper_id = str(paper.get("paper_id", ""))
        title_key = _normalise_title(paper.get("title", ""))
        if paper_id in existing_ids or title_key in existing_titles:
            skipped.append(paper_id or paper.get("title", ""))
            continue
        new_papers.append(paper)

    if skipped:
        print(f"[academic-incremental] skipped {len(skipped)} duplicate papers: {skipped[:8]}")
    if not new_papers:
        print("[academic-incremental] no new papers to add")
        return existing_records, [], set(), {"stages": []}

    provider, config = build_academic_runtime_config(llm_config_path)
    print(f"[academic-incremental] extracting {len(new_papers)} new papers with {provider}/{getattr(config, 'model', '')}")
    extraction_before = academic_metrics_snapshot()
    extraction_started = time.perf_counter()
    extraction_stage_id = metrics.begin_stage("academic_extraction") if metrics else ""

    def update_extraction(completed: int, total: int) -> None:
        if metrics:
            metrics.update_stage(
                extraction_stage_id,
                academic_metrics_delta(academic_metrics_snapshot(), extraction_before),
                details={"completed_papers": completed, "total_papers": total},
            )

    try:
        new_records = extract_structured_records(
            new_papers,
            provider=provider,
            config=config,
            existing={},
            progress_callback=update_extraction,
        )
    except Exception:
        if metrics:
            metrics.finish_stage(
                extraction_stage_id,
                academic_metrics_delta(academic_metrics_snapshot(), extraction_before),
                status="failed",
            )
        raise
    extraction_stage = {
        "name": "academic_extraction",
        "elapsed_seconds": time.perf_counter() - extraction_started,
        "counters": academic_metrics_delta(academic_metrics_snapshot(), extraction_before),
    }
    if metrics:
        metrics.finish_stage(
            extraction_stage_id,
            extraction_stage["counters"],
            details={"completed_papers": len(new_papers), "total_papers": len(new_papers)},
        )

    taxonomy_before = academic_metrics_snapshot()
    taxonomy_started = time.perf_counter()
    taxonomy_stage_id = metrics.begin_stage("taxonomy_normalization") if metrics else ""
    try:
        (
            combined_records,
            taxonomy_tree,
            vis_graph,
            method_vis_graph,
            enriched_new_records,
            incremental_meta,
        ) = build_incremental_outputs(
            existing_records=existing_records,
            new_records=new_records,
            provider=provider,
            config=config,
        )
    except Exception:
        if metrics:
            metrics.finish_stage(
                taxonomy_stage_id,
                academic_metrics_delta(academic_metrics_snapshot(), taxonomy_before),
                status="failed",
            )
        raise
    taxonomy_stage = {
        "name": "taxonomy_normalization",
        "elapsed_seconds": time.perf_counter() - taxonomy_started,
        "counters": academic_metrics_delta(academic_metrics_snapshot(), taxonomy_before),
    }
    if metrics:
        metrics.finish_stage(taxonomy_stage_id, taxonomy_stage["counters"])

    save_academic_outputs(
        enriched_records=combined_records,
        taxonomy_tree=taxonomy_tree,
        vis_graph=vis_graph,
        method_vis_graph=method_vis_graph,
        provider=provider,
        model=str(getattr(config, "model", "")),
        raw_dir=incremental_raw_dir,
        structured_path=structured_path,
        taxonomy_path=taxonomy_path,
        graph_path=graph_path,
        academic_bundle_path=academic_bundle_path,
        csv_path=csv_path,
        plot_path=plot_path,
        incremental_meta=incremental_meta,
    )

    affected = set(incremental_meta.get("affected_top_themes") or [])
    print(f"[academic-incremental] added {len(enriched_new_records)} papers; affected top_theme={sorted(affected)}")
    if provider == "openai":
        print("[academic-incremental] " + format_token_usage("LLM tokens"))
    return combined_records, enriched_new_records, affected, {
        "stages": [extraction_stage, taxonomy_stage]
    }
