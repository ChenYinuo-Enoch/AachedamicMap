from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run only per-paper entity/relationship extraction for ontology evaluation."
    )
    parser.add_argument("--structured", required=True, type=Path)
    parser.add_argument(
        "--llm-config",
        type=Path,
        default=ROOT / "AcademicMap" / "llm_config.json",
    )
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--paper-workers", type=int, default=4)
    parser.add_argument(
        "--request-timeout",
        type=int,
        default=None,
        help="Evaluation-only transport timeout override in seconds.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _public_settings(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "provider": settings.get("provider"),
        "model": settings.get("model"),
        "base_url": settings.get("base_url"),
        "timeout": settings.get("timeout"),
        "paper_workers": settings.get("paper_workers"),
    }


def _load_structured_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("records")
    if not isinstance(payload, list):
        raise ValueError(
            "--structured must contain a record list or an AcademicMap bundle "
            f"with a 'records' list: {path}"
        )
    return [
        item
        for item in payload
        if isinstance(item, dict) and str(item.get("paper_id") or "").strip()
    ]


def _validate_worker_result(result: dict[str, Any]) -> None:
    counters = result.get("counters") or {}
    failures = int(counters.get("failures") or 0)
    successes = int(counters.get("successful_requests") or 0)
    if failures or successes < 1:
        raise RuntimeError(
            "Per-paper extraction did not complete a successful model request: "
            f"paper_id={result.get('paper_id', '')}, "
            f"successful_requests={successes}, failures={failures}"
        )


def main() -> int:
    args = _parse_args()
    structured = args.structured.expanduser().resolve()
    llm_config = args.llm_config.expanduser().resolve()
    run_root = args.run_root.expanduser().resolve()
    if not structured.is_file():
        raise FileNotFoundError(f"Structured input is missing: {structured}")
    if not llm_config.is_file():
        raise FileNotFoundError(f"LLM config is missing: {llm_config}")
    if args.paper_workers < 1:
        raise ValueError("--paper-workers must be at least 1")
    if args.request_timeout is not None and args.request_timeout < 1:
        raise ValueError("--request-timeout must be at least 1")
    if run_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Run root already exists: {run_root}. Pass --overwrite to replace it."
            )
        shutil.rmtree(run_root)

    from academicmap_pipeline.metrics import add_counters, empty_counters
    from academicmap_pipeline.settings import load_academic_llm_settings
    from academicmap_pipeline.theme_stage import (
        _paper_extraction_worker,
        _paper_task,
        _theme_context,
        merge_subdir_progress_to_root,
        write_theme_inputs,
    )

    settings = load_academic_llm_settings(llm_config)
    settings.update(
        {
            "paper_workers": args.paper_workers,
            "synonym_cache_mode": "off",
            "synonym_cache": "",
        }
    )
    if args.request_timeout is not None:
        settings["timeout"] = args.request_timeout
    records = _load_structured_records(structured)
    if not records:
        raise ValueError(f"No paper records found in structured input: {structured}")
    theme_dirs = write_theme_inputs(records, run_root)
    tasks: list[dict[str, Any]] = []
    theme_paper_counts: dict[Path, int] = {}
    for theme_dir in theme_dirs:
        papers, meta = _theme_context(theme_dir)
        theme_paper_counts[theme_dir] = len(papers)
        tasks.extend(
            _paper_task(theme_dir, index, paper, meta, settings, "ontology_evaluation")
            for index, paper in enumerate(papers, start=1)
        )

    started = time.perf_counter()
    aggregate = empty_counters()
    paper_results: list[dict[str, Any]] = []
    context = multiprocessing.get_context("spawn")
    print(
        f"[ontology-eval] papers={len(tasks)} themes={len(theme_dirs)} "
        f"workers={args.paper_workers} model={settings['model']}",
        flush=True,
    )
    def consume_result(result: dict[str, Any], completed: int) -> None:
        nonlocal aggregate
        _validate_worker_result(result)
        aggregate = add_counters(aggregate, result["counters"])
        paper_results.append(
            {
                "theme": result["theme"],
                "paper_id": result["paper_id"],
                "run_index": result["run_index"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
        )
        print(
            f"[ontology-eval] completed={completed}/{len(tasks)} "
            f"paper_id={result['paper_id']} elapsed={result['elapsed_seconds']:.1f}s",
            flush=True,
        )

    if args.paper_workers == 1:
        for completed, task in enumerate(tasks, start=1):
            consume_result(_paper_extraction_worker(task), completed)
    else:
        with ProcessPoolExecutor(
            max_workers=args.paper_workers,
            mp_context=context,
        ) as executor:
            future_map = {
                executor.submit(_paper_extraction_worker, task): task for task in tasks
            }
            try:
                for completed, future in enumerate(as_completed(future_map), start=1):
                    consume_result(future.result(), completed)
            except BaseException:
                for future in future_map:
                    future.cancel()
                raise

    merged_progress: list[str] = []
    for theme_dir in theme_dirs:
        path = merge_subdir_progress_to_root(
            theme_dir / "methods_run",
            expected_subdirs=list(range(1, theme_paper_counts[theme_dir] + 1)),
        )
        if path is None:
            raise RuntimeError(f"Could not merge extraction outputs for {theme_dir}")
        merged_progress.append(str(path))

    summary = {
        "status": "completed",
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "paper_count": len(tasks),
        "theme_count": len(theme_dirs),
        "settings": _public_settings(settings),
        "artifacts": {
            "entity_ontology_sha256": _sha256(
                ROOT / "methods_relationship_code_2" / "resources" / "ontology_entities.yaml"
            ),
            "relation_ontology_sha256": _sha256(
                ROOT / "methods_relationship_code_2" / "resources" / "ontology_relations.yaml"
            ),
            "extraction_prompt_sha256": _sha256(
                ROOT
                / "methods_relationship_code_2"
                / "resources"
                / "single_extraction_prompt.txt"
            ),
            "structured_sha256": _sha256(structured),
        },
        "request_totals": aggregate,
        "merged_progress": merged_progress,
        "papers": sorted(
            paper_results,
            key=lambda item: (item["theme"], item["run_index"], item["paper_id"]),
        ),
    }
    summary_path = run_root / "extraction_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[ontology-eval] summary={summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
