"""Prepare top-theme inputs and run per-paper extraction workers."""

from __future__ import annotations

import json
import multiprocessing
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .metrics import (
    PipelineMetrics,
    add_counters,
    capture_timing_record,
    empty_counters,
    subtract_counters,
)
from .settings import _add_methods_to_path, apply_methods_llm_settings


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "-", str(text or "").strip().lower()).strip("-")
    return cleaned or "unknown"


def _paper_number(record: dict[str, Any], fallback: int) -> int:
    paper_id = str(record.get("paper_id") or "")
    match = re.search(r"(\d+)$", paper_id)
    if match:
        return int(match.group(1))
    return fallback


def load_records(structured_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(structured_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"structured output must be a list: {structured_path}")
    return [item for item in payload if isinstance(item, dict) and item.get("paper_id")]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_theme_inputs(records: list[dict[str, Any]], run_root: Path) -> list[Path]:
    run_root.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record.get("top_theme") or "Other").strip() or "Other"].append(record)

    theme_dirs: list[Path] = []
    for theme, items in sorted(groups.items(), key=lambda pair: pair[0].lower()):
        theme_dir = run_root / _slugify(theme)
        theme_dir.mkdir(parents=True, exist_ok=True)
        theme_dirs.append(theme_dir)

        paper_ids: list[str] = []
        paper_index_to_id: dict[str, str] = {}
        paper_run_index_to_id: dict[str, str] = {}
        lines: list[str] = []
        for fallback, record in enumerate(items, start=1):
            number = _paper_number(record, fallback)
            paper_id = str(record["paper_id"])
            paper_ids.append(paper_id)
            paper_index_to_id[str(number)] = paper_id
            paper_run_index_to_id[str(fallback)] = paper_id
            lines.extend(
                [
                    f"Paper {number}",
                    f"Title: {record.get('title', '')}",
                    f"Abstract: {record.get('abstract', '')}",
                    f"PDF: {record.get('url', '')}",
                    "=" * 80,
                    "",
                ]
            )

        (theme_dir / "papers.txt").write_text("\n".join(lines), encoding="utf-8")
        meta = {
            "top_theme": theme,
            "theme_slug": theme_dir.name,
            "paper_count": len(items),
            "paper_ids": paper_ids,
            "paper_index_to_id": paper_index_to_id,
            "paper_run_index_to_id": paper_run_index_to_id,
        }
        (theme_dir / "theme_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return theme_dirs


def merge_subdir_progress_to_root(
    output_root: Path,
    expected_subdirs: list[int],
) -> Path | None:
    merged: dict[str, Any] = {
        "completed_indices": [],
        "all_keywords": {},
        "all_relationships": [],
        "all_structured_relationships": [],
        "rejected_relationships": [],
    }
    seen_completed: set[int] = set()

    for idx in expected_subdirs:
        child = output_root / str(idx)
        progress_path = child / "progress.json"
        if not progress_path.is_file():
            print(f"[warn] missing per-paper progress, skipped: {progress_path}")
            continue
        data = json.loads(progress_path.read_text(encoding="utf-8"))
        merged["all_relationships"].extend(data.get("all_relationships") or [])
        merged["all_structured_relationships"].extend(data.get("all_structured_relationships") or [])
        merged["rejected_relationships"].extend(data.get("rejected_relationships") or [])
        for key, value in (data.get("all_keywords") or {}).items():
            merged["all_keywords"][key] = value
        for completed in data.get("completed_indices") or []:
            seen_completed.add(int(completed))

    if not merged["all_keywords"]:
        return None

    merged["completed_indices"] = sorted(seen_completed)
    merged["all_keywords"] = {
        str(key): merged["all_keywords"][str(key)]
        for key in sorted(int(x) for x in merged["all_keywords"])
    }
    out_path = output_root / "progress.json"
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def _paper_extraction_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Spawn-safe paper worker; every task owns a unique output directory."""
    _add_methods_to_path()
    import single  # type: ignore
    from llm_output_utils import metrics_snapshot, reset_metrics  # type: ignore

    settings = dict(task["llm_settings"])
    settings["synonym_cache_mode"] = "off"
    settings["synonym_cache"] = ""
    apply_methods_llm_settings(settings)
    reset_metrics()
    single.reset_kv_cache_timing_stats()
    paper = task["paper"]
    title = str(paper.get("title") or "").replace("\n", " ").strip()[:80]
    timing_records: list[dict[str, Any]] = []
    metadata = {
        "mode": task["mode"],
        "theme": task["theme"],
        "paper_index": task["run_index"],
        "paper_id": paper.get("academic_paper_id", ""),
        "title": title,
        "timing_source": "worker",
    }
    try:
        with capture_timing_record(
            "single_extraction",
            record_kind="paper",
            metadata=metadata,
            sink=timing_records.append,
        ):
            single.run_extraction(
                papers_file=task["papers_file"],
                output_root=task["output_root"],
                run_subdir=task["run_index"],
                papers_subset=[paper],
                clean_run_dir=True,
            )
    except BaseException as exc:
        try:
            setattr(exc, "_academicmap_timing_record", timing_records[-1])
            setattr(exc, "_academicmap_kv_cache_stats", single.get_kv_cache_timing_stats())
        except Exception:
            pass
        raise
    timing_record = timing_records[-1]
    return {
        "theme": task["theme"],
        "run_index": task["run_index"],
        "paper_id": paper.get("academic_paper_id", ""),
        "elapsed_seconds": timing_record["elapsed_seconds"],
        "counters": metrics_snapshot(),
        "timing_record": timing_record,
        "kv_cache_timing": single.get_kv_cache_timing_stats(),
    }


def _theme_context(theme_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _add_methods_to_path()
    import single  # type: ignore

    papers_file = theme_dir / "papers.txt"
    papers = single.parse_papers(str(papers_file))
    if not papers:
        raise ValueError(f"no papers parsed from {papers_file}")
    meta = json.loads((theme_dir / "theme_meta.json").read_text(encoding="utf-8"))
    return papers, meta


def _paper_task(
    theme_dir: Path,
    run_index: int,
    paper: dict[str, Any],
    meta: dict[str, Any],
    llm_settings: dict[str, Any],
    run_mode: str = "full",
    academic_paper_id: str = "",
) -> dict[str, Any]:
    paper_index_to_id = meta.get("paper_index_to_id") or {}
    paper_run_index_to_id = meta.get("paper_run_index_to_id") or {}
    paper_run = dict(paper)
    paper_run["run_index"] = run_index
    paper_run["academic_paper_id"] = (
        academic_paper_id
        or paper_run_index_to_id.get(str(run_index))
        or paper_index_to_id.get(str(paper.get("index")), "")
    )
    return {
        "theme": str(meta.get("top_theme") or theme_dir.name),
        "theme_dir": str(theme_dir),
        "papers_file": str(theme_dir / "papers.txt"),
        "output_root": str(theme_dir / "methods_run"),
        "run_index": run_index,
        "paper": paper_run,
        "llm_settings": llm_settings,
        "mode": run_mode,
    }


def _existing_paper_runs(output_root: Path) -> dict[str, int]:
    result: dict[str, int] = {}
    if not output_root.is_dir():
        return result
    for child in sorted(output_root.iterdir(), key=lambda path: path.name):
        if not child.is_dir() or not child.name.isdigit():
            continue
        progress_path = child / "progress.json"
        if not progress_path.is_file():
            continue
        payload = json.loads(progress_path.read_text(encoding="utf-8"))
        for entry in (payload.get("all_keywords") or {}).values():
            if not isinstance(entry, dict):
                continue
            paper_id = str(
                entry.get("academic_paper_id") or entry.get("paper_id") or ""
            ).strip()
            if not paper_id:
                continue
            if paper_id in result and result[paper_id] != int(child.name):
                raise RuntimeError(
                    f"duplicate per-paper progress for paper_id={paper_id}: "
                    f"{result[paper_id]} and {child.name}"
                )
            result[paper_id] = int(child.name)
    return result


def run_themes_parallel(
    run_root: Path,
    structured_path: Path,
    llm_settings: dict[str, Any],
    *,
    paper_workers: int,
    metrics: PipelineMetrics | None,
    skip_existing: bool = False,
    affected_themes: set[str] | None = None,
    new_paper_ids: set[str] | None = None,
) -> list[Path]:
    """Extract all pending papers in one process pool, then finalize themes in order."""
    _add_methods_to_path()
    import entities_synonym  # type: ignore
    import frontend_bundle  # type: ignore
    import synonym_detector  # type: ignore
    from llm_output_utils import metrics_snapshot  # type: ignore

    run_mode = "incremental" if affected_themes is not None else "full"
    incremental_paper_ids = {
        str(value).strip() for value in (new_paper_ids or set()) if str(value).strip()
    }
    entities_synonym.reset_kv_cache_timing_stats()

    theme_dirs = sorted(
        [path for path in run_root.iterdir() if path.is_dir() and (path / "theme_meta.json").is_file()],
        key=lambda path: path.name,
    )
    selected: list[Path] = []
    tasks: list[dict[str, Any]] = []
    expected_subdirs_by_theme: dict[Path, list[int]] = {}
    for theme_dir in theme_dirs:
        frontend_path = theme_dir / "methods_run" / "frontend_bundle.json"
        papers, meta = _theme_context(theme_dir)
        theme = str(meta.get("top_theme") or "")
        incremental = affected_themes is not None
        should_run = (
            theme in (affected_themes or set()) or not frontend_path.is_file()
            if incremental
            else not (skip_existing and frontend_path.is_file())
        )
        if not should_run:
            print(f"[theme] reused {theme_dir.name}: {frontend_path}")
            continue
        selected.append(theme_dir)
        if incremental:
            output_root = theme_dir / "methods_run"
            existing_runs = _existing_paper_runs(output_root)
            used_run_indices = set(existing_runs.values())
            next_run_index = max(used_run_indices, default=0) + 1
            paper_index_to_id = meta.get("paper_index_to_id") or {}
            paper_run_index_to_id = meta.get("paper_run_index_to_id") or {}
            expected_subdirs: list[int] = []
            for source_run_index, paper in enumerate(papers, start=1):
                paper_id = str(
                    paper_run_index_to_id.get(str(source_run_index))
                    or paper_index_to_id.get(str(paper.get("index")), "")
                    or ""
                ).strip()
                if not paper_id:
                    raise ValueError(
                        f"theme {theme!r} contains a paper without stable paper_id"
                    )
                storage_run_index = existing_runs.get(paper_id)
                if storage_run_index is None:
                    while next_run_index in used_run_indices:
                        next_run_index += 1
                    storage_run_index = next_run_index
                    used_run_indices.add(storage_run_index)
                    next_run_index += 1
                expected_subdirs.append(storage_run_index)
                progress_path = output_root / str(storage_run_index) / "progress.json"
                if paper_id not in incremental_paper_ids:
                    if not _existing_progress_matches(
                        progress_path,
                        storage_run_index,
                        paper_id,
                        str(paper.get("title") or ""),
                    ):
                        raise RuntimeError(
                            "incremental update is missing reusable progress for old "
                            f"paper_id={paper_id}: {progress_path}"
                        )
                    continue
                task = _paper_task(
                    theme_dir,
                    storage_run_index,
                    paper,
                    meta,
                    llm_settings,
                    run_mode,
                    academic_paper_id=paper_id,
                )
                if _existing_progress_matches(
                    progress_path,
                    storage_run_index,
                    paper_id,
                    str(paper.get("title") or ""),
                ):
                    continue
                tasks.append(task)
            expected_subdirs_by_theme[theme_dir] = expected_subdirs
        else:
            expected_subdirs_by_theme[theme_dir] = list(range(1, len(papers) + 1))
            for run_index, paper in enumerate(papers, start=1):
                tasks.append(
                    _paper_task(
                        theme_dir,
                        run_index,
                        paper,
                        meta,
                        llm_settings,
                        run_mode,
                    )
                )

    extraction_stage = metrics.begin_stage("paper_relationship_extraction") if metrics else ""
    aggregate = empty_counters()
    completed = 0
    if tasks:
        context = multiprocessing.get_context("spawn")
        worker_count = max(1, paper_workers)
        phase_context = metrics.timed_stage(
            "single_extraction",
            record_kind="phase",
            metadata={
                "mode": run_mode,
                "workers": worker_count,
                "paper_count": len(tasks),
            },
        ) if metrics else nullcontext()
        with phase_context:
            with ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as executor:
                task_source = iter(tasks)
                future_map: dict[Any, tuple[dict[str, Any], float]] = {}
                for _ in range(min(worker_count, len(tasks))):
                    task = next(task_source)
                    future_map[executor.submit(_paper_extraction_worker, task)] = (
                        task,
                        time.perf_counter(),
                    )
                try:
                    while future_map:
                        future = next(as_completed(tuple(future_map)))
                        task, submitted_at = future_map.pop(future)
                        try:
                            result = future.result()
                        except BaseException as exc:
                            if metrics:
                                record = getattr(exc, "_academicmap_timing_record", None)
                                if not isinstance(record, dict):
                                    paper = task["paper"]
                                    record = {
                                        "stage": "single_extraction",
                                        "display_name": "single.run_extraction 逐篇抽取与补救",
                                        "record_kind": "paper",
                                        "elapsed_seconds": round(
                                            max(0.0, time.perf_counter() - submitted_at), 3
                                        ),
                                        "success": False,
                                        "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                                        "metadata": {
                                            "mode": run_mode,
                                            "theme": task["theme"],
                                            "paper_index": task["run_index"],
                                            "paper_id": paper.get("academic_paper_id", ""),
                                            "title": str(paper.get("title") or "")
                                            .replace("\n", " ")
                                            .strip()[:80],
                                            "timing_source": "parent_fallback",
                                        },
                                    }
                                metrics.add_timing_record(record, flush=False)
                                kv_stats = getattr(exc, "_academicmap_kv_cache_stats", None)
                                if isinstance(kv_stats, dict):
                                    metrics.add_kv_cache_detail(
                                        "single_extraction", kv_stats, flush=False
                                    )
                            raise
                        aggregate = add_counters(aggregate, result["counters"])
                        completed += 1
                        print(
                            f"[paper-worker] {completed}/{len(tasks)} "
                            f"theme={result['theme']} paper_id={result['paper_id']} "
                            f"elapsed={result['elapsed_seconds']:.1f}s",
                            flush=True,
                        )
                        if metrics:
                            metrics.add_timing_record(result["timing_record"], flush=False)
                            metrics.add_kv_cache_detail(
                                "single_extraction", result["kv_cache_timing"], flush=False
                            )
                            metrics.update_stage(
                                extraction_stage,
                                aggregate,
                                details={"completed_papers": completed, "total_papers": len(tasks)},
                            )
                        try:
                            next_task = next(task_source)
                        except StopIteration:
                            next_task = None
                        if next_task is not None:
                            future_map[executor.submit(_paper_extraction_worker, next_task)] = (
                                next_task,
                                time.perf_counter(),
                            )
                except BaseException:
                    for pending in future_map:
                        pending.cancel()
                    if metrics:
                        metrics.finish_stage(extraction_stage, aggregate, status="failed")
                    raise
    if metrics:
        metrics.finish_stage(
            extraction_stage,
            aggregate,
            details={"completed_papers": completed, "total_papers": len(tasks)},
        )

    apply_methods_llm_settings(llm_settings)
    bundles: list[Path] = []
    selected_set = set(selected)
    for theme_dir in theme_dirs:
        frontend_path = theme_dir / "methods_run" / "frontend_bundle.json"
        if theme_dir not in selected_set:
            if not frontend_path.is_file():
                raise FileNotFoundError(f"Missing reused theme bundle: {frontend_path}")
            bundles.append(frontend_path)
            continue
        papers, _ = _theme_context(theme_dir)
        output_root = theme_dir / "methods_run"
        progress_path = merge_subdir_progress_to_root(
            output_root,
            expected_subdirs=expected_subdirs_by_theme[theme_dir],
        )
        if not progress_path:
            raise RuntimeError(f"failed to merge progress files for {theme_dir}")
        stage_id = metrics.begin_stage("theme_synonyms", theme_dir.name) if metrics else ""
        before = metrics_snapshot()
        if metrics:
            synonym_detector.set_progress_callback(
                lambda snapshot, sid=stage_id, base=before: metrics.update_stage(
                    sid,
                    subtract_counters(snapshot, base),
                )
            )
        try:
            timing_context = metrics.timed_stage(
                "theme_synonym",
                record_kind="theme",
                metadata={
                    "mode": run_mode,
                    "theme": theme_dir.name,
                    "progress_path": str(progress_path),
                },
            ) if metrics else nullcontext()
            with timing_context:
                query_entities: set[str] | None = None
                existing_synonym_map: dict[str, str] | None = None
                existing_entity_type_map: dict[str, str] | None = None
                if incremental_paper_ids:
                    if frontend_path.is_file():
                        previous_bundle = json.loads(
                            frontend_path.read_text(encoding="utf-8")
                        )
                        existing_entity_type_map = {}
                        for entity in previous_bundle.get("entities") or []:
                            entity_type = str(
                                entity.get("type") or entity.get("core_type") or ""
                            ).strip()
                            if not entity_type:
                                continue
                            names = [entity.get("name")] + list(
                                entity.get("aliases") or []
                            )
                            for name in names:
                                if str(name or "").strip():
                                    existing_entity_type_map[str(name).strip()] = entity_type
                    progress_payload = json.loads(progress_path.read_text(encoding="utf-8"))
                    old_entities = {
                        str(keyword).strip()
                        for entry in (progress_payload.get("all_keywords") or {}).values()
                        if str(
                            entry.get("academic_paper_id")
                            or entry.get("paper_id")
                            or ""
                        ).strip()
                        not in incremental_paper_ids
                        for keyword in entry.get("keywords") or []
                        if str(keyword).strip()
                    }
                    query_entities = {
                        str(keyword).strip()
                        for entry in (progress_payload.get("all_keywords") or {}).values()
                        if str(
                            entry.get("academic_paper_id")
                            or entry.get("paper_id")
                            or ""
                        ).strip()
                        in incremental_paper_ids
                        for keyword in entry.get("keywords") or []
                        if str(keyword).strip()
                    }
                    synonym_path = output_root / "synonym_map.json"
                    if synonym_path.is_file():
                        payload = json.loads(synonym_path.read_text(encoding="utf-8"))
                        if isinstance(payload, dict):
                            existing_synonym_map = {
                                str(key): str(value) for key, value in payload.items()
                            }
                    query_entities = {
                        entity
                        for entity in query_entities
                        if entity not in old_entities
                        and entity not in (existing_synonym_map or {})
                    }
                entities_synonym.run_entities_synonym(
                    progress_path,
                    query_entities=query_entities,
                    existing_synonym_map=existing_synonym_map,
                    existing_entity_type_map=existing_entity_type_map,
                )
                if query_entities is not None:
                    updated_map: dict[str, str] = {}
                    synonym_path = output_root / "synonym_map.json"
                    if synonym_path.is_file():
                        raw_map = json.loads(synonym_path.read_text(encoding="utf-8"))
                        if isinstance(raw_map, dict):
                            updated_map = {
                                str(key): str(value) for key, value in raw_map.items()
                            }

                    def canonical_name(name: str) -> str:
                        current = name
                        visited: set[str] = set()
                        while current in updated_map and current not in visited:
                            visited.add(current)
                            current = updated_map[current]
                        return current

                    canonical_old_entities = {
                        canonical_name(entity) for entity in old_entities
                    }
                    unmatched = sorted(
                        {
                            canonical_name(entity)
                            for entity in query_entities
                            if canonical_name(entity) not in canonical_old_entities
                        },
                        key=str.casefold,
                    )
                    write_json(
                        output_root / "incremental_unmatched_entities.json",
                        {
                            "new_paper_ids": sorted(incremental_paper_ids),
                            "query_entities": sorted(query_entities, key=str.casefold),
                            "unmatched_entities": unmatched,
                        },
                    )
            after = metrics_snapshot()
            if metrics:
                metrics.set_kv_cache_detail(
                    "entities_synonym",
                    entities_synonym.get_kv_cache_timing_stats(),
                    flush=False,
                )
                metrics.finish_stage(stage_id, subtract_counters(after, before))
        except BaseException:
            after = metrics_snapshot()
            if metrics:
                metrics.set_kv_cache_detail(
                    "entities_synonym",
                    entities_synonym.get_kv_cache_timing_stats(),
                    flush=False,
                )
                metrics.finish_stage(stage_id, subtract_counters(after, before), status="failed")
            raise
        finally:
            synonym_detector.set_progress_callback(None)
        bundles.append(
            frontend_bundle.export_frontend_bundle(
                output_root,
                output_path=frontend_path,
                academic_records_path=structured_path,
            )
        )
    return bundles


def run_theme_pipeline(
    theme_dir: Path,
    structured_path: Path,
    llm_settings: dict[str, Any],
    skip_existing: bool = True,
) -> Path:
    """Run the original methods_relationship core pipeline inside one top_theme."""
    _add_methods_to_path()
    import entities_synonym  # type: ignore
    import frontend_bundle  # type: ignore
    import single  # type: ignore
    apply_methods_llm_settings(llm_settings)

    papers_file = theme_dir / "papers.txt"
    output_root_name = "methods_run"
    output_root = theme_dir / output_root_name
    frontend_path = output_root / "frontend_bundle.json"
    if skip_existing and frontend_path.is_file():
        print(f"[theme] skip existing {theme_dir.name}: {frontend_path}")
        return frontend_path

    papers = single.parse_papers(str(papers_file))
    if not papers:
        raise ValueError(f"no papers parsed from {papers_file}")
    theme_meta = json.loads((theme_dir / "theme_meta.json").read_text(encoding="utf-8"))
    paper_index_to_id = theme_meta.get("paper_index_to_id") or {}
    paper_run_index_to_id = theme_meta.get("paper_run_index_to_id") or {}

    for run_index, paper in enumerate(papers, start=1):
        paper_run = dict(paper)
        paper_run["run_index"] = run_index
        paper_run["academic_paper_id"] = (
            paper_run_index_to_id.get(str(run_index))
            or paper_index_to_id.get(str(paper.get("index")), "")
        )
        single.run_extraction(
            papers_file=str(papers_file),
            output_root=str(output_root),
            run_subdir=run_index,
            papers_subset=[paper_run],
            clean_run_dir=True,
        )

    progress_path = merge_subdir_progress_to_root(output_root, expected_subdirs=list(range(1, len(papers) + 1)))
    if not progress_path:
        raise RuntimeError(f"failed to merge progress files for {theme_dir}")

    entities_synonym.run_entities_synonym(progress_path)
    return frontend_bundle.export_frontend_bundle(
        output_root,
        output_path=frontend_path,
        academic_records_path=structured_path,
    )


def _normalise_title(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _existing_progress_matches(
    progress_path: Path,
    slot: int,
    expected_paper_id: str,
    expected_title: str,
) -> bool:
    if not progress_path.is_file():
        return False
    data = json.loads(progress_path.read_text(encoding="utf-8"))
    entries = [
        value
        for value in (data.get("all_keywords") or {}).values()
        if isinstance(value, dict)
    ]
    entry = next(
        (
            value
            for value in entries
            if expected_paper_id
            and str(
                value.get("academic_paper_id") or value.get("paper_id") or ""
            ).strip()
            == expected_paper_id
        ),
        entries[0] if len(entries) == 1 else None,
    )
    if not isinstance(entry, dict):
        return False

    actual_paper_id = str(entry.get("academic_paper_id") or "").strip()
    if expected_paper_id and actual_paper_id and actual_paper_id != expected_paper_id:
        raise RuntimeError(
            "existing per-paper progress does not match the requested paper_id: "
            f"{progress_path} has paper_id={actual_paper_id}, expected={expected_paper_id}"
        )

    actual_title = _normalise_title(entry.get("title", ""))
    if actual_title and actual_title != _normalise_title(expected_title):
        raise RuntimeError(
            "existing per-paper progress title does not match the requested paper: "
            f"{progress_path} has title={entry.get('title', '')!r}, expected={expected_title!r}"
        )

    return True


def run_theme_pipeline_incremental(
    theme_dir: Path,
    structured_path: Path,
    llm_settings: dict[str, Any],
) -> Path:
    """Update one top_theme without re-extracting papers that already have progress."""
    _add_methods_to_path()
    import entities_synonym  # type: ignore
    import frontend_bundle  # type: ignore
    import single  # type: ignore
    apply_methods_llm_settings(llm_settings)

    papers_file = theme_dir / "papers.txt"
    output_root = theme_dir / "methods_run"
    output_root.mkdir(parents=True, exist_ok=True)
    frontend_path = output_root / "frontend_bundle.json"

    papers = single.parse_papers(str(papers_file))
    if not papers:
        raise ValueError(f"no papers parsed from {papers_file}")
    theme_meta = json.loads((theme_dir / "theme_meta.json").read_text(encoding="utf-8"))
    paper_index_to_id = theme_meta.get("paper_index_to_id") or {}
    paper_run_index_to_id = theme_meta.get("paper_run_index_to_id") or {}

    reused = 0
    extracted = 0
    existing_runs = _existing_paper_runs(output_root)
    used_run_indices = set(existing_runs.values())
    next_run_index = max(used_run_indices, default=0) + 1
    expected_subdirs: list[int] = []
    for source_run_index, paper in enumerate(papers, start=1):
        expected_paper_id = (
            paper_run_index_to_id.get(str(source_run_index))
            or paper_index_to_id.get(str(paper.get("index")), "")
        )
        run_index = existing_runs.get(expected_paper_id)
        if run_index is None:
            while next_run_index in used_run_indices:
                next_run_index += 1
            run_index = next_run_index
            used_run_indices.add(run_index)
            next_run_index += 1
        expected_subdirs.append(run_index)
        progress_path = output_root / str(run_index) / "progress.json"
        if _existing_progress_matches(
            progress_path,
            run_index,
            expected_paper_id,
            paper.get("title", ""),
        ):
            reused += 1
            continue

        paper_run = dict(paper)
        paper_run["run_index"] = run_index
        paper_run["academic_paper_id"] = expected_paper_id
        single.run_extraction(
            papers_file=str(papers_file),
            output_root=str(output_root),
            run_subdir=run_index,
            papers_subset=[paper_run],
            clean_run_dir=True,
        )
        extracted += 1

    progress_path = merge_subdir_progress_to_root(
        output_root, expected_subdirs=expected_subdirs
    )
    if not progress_path:
        raise RuntimeError(f"failed to merge progress files for {theme_dir}")

    print(f"[theme] {theme_dir.name}: reused {reused} papers, extracted {extracted} new/missing papers")
    entities_synonym.run_entities_synonym(progress_path)
    return frontend_bundle.export_frontend_bundle(
        output_root,
        output_path=frontend_path,
        academic_records_path=structured_path,
    )


def run_all_themes(
    run_root: Path,
    structured_path: Path,
    llm_settings: dict[str, Any],
    skip_existing: bool = True,
) -> list[Path]:
    theme_dirs = sorted(
        [path for path in run_root.iterdir() if path.is_dir() and (path / "theme_meta.json").is_file()],
        key=lambda p: p.name,
    )
    bundles: list[Path] = []
    for theme_dir in theme_dirs:
        print(f"\n========== top_theme: {theme_dir.name} ==========")
        bundles.append(run_theme_pipeline(theme_dir, structured_path, llm_settings, skip_existing=skip_existing))
    return bundles
