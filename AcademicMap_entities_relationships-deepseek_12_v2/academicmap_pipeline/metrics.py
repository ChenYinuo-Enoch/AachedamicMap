from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator


COUNTER_KEYS = (
    "logical_requests",
    "http_attempts",
    "successful_requests",
    "retries",
    "failures",
    "cache_hits",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
)

TIMING_STAGE_NAMES = {
    "academic_map": "AcademicMap classification",
    "single_extraction": "Per-paper relationship extraction",
    "theme_synonym": "Within-theme baseline synonym resolution",
    "cross_theme_synonym": "Cross-theme baseline synonym resolution",
    "constraint_pipeline": "DeepSeek 10 candidate correction",
    "bundle_assembly": "Unified bundle assembly",
}

KV_CACHE_CONTEXTS = ("single_extraction", "entities_synonym")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def empty_counters() -> dict[str, int]:
    return {key: 0 for key in COUNTER_KEYS}


def normalize_counters(value: dict[str, Any] | None) -> dict[str, int]:
    source = value or {}
    return {key: int(source.get(key) or 0) for key in COUNTER_KEYS}


def add_counters(*values: dict[str, Any] | None) -> dict[str, int]:
    result = empty_counters()
    for value in values:
        normalized = normalize_counters(value)
        for key in COUNTER_KEYS:
            result[key] += normalized[key]
    return result


def subtract_counters(after: dict[str, Any], before: dict[str, Any]) -> dict[str, int]:
    right = normalize_counters(after)
    left = normalize_counters(before)
    return {key: max(0, right[key] - left[key]) for key in COUNTER_KEYS}


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _round_seconds(value: Any) -> float:
    return round(max(0.0, float(value or 0.0)), 3)


def _error_text(exc: BaseException) -> str:
    message = str(exc).replace("\n", " ").strip()
    if len(message) > 300:
        message = f"{message[:297]}..."
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _metadata_text(metadata: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("mode", "theme", "paper_index", "paper_id", "title", "workers", "paper_count"):
        value = metadata.get(key)
        if value not in (None, ""):
            parts.append(f"{key}={str(value).replace(chr(10), ' ')}")
    return " | ".join(parts)


@contextmanager
def capture_timing_record(
    stage: str,
    *,
    display_name: str | None = None,
    record_kind: str = "stage",
    metadata: dict[str, Any] | None = None,
    sink: Callable[[dict[str, Any]], None] | None = None,
) -> Iterator[None]:
    """Measure one existing operation without changing its exception behavior."""
    details = dict(metadata or {})
    label = display_name or TIMING_STAGE_NAMES.get(stage, stage)
    suffix = _metadata_text(details)
    print(f"[TIMER START] {label}{f' | {suffix}' if suffix else ''}", flush=True)
    started = time.perf_counter()
    caught: BaseException | None = None
    try:
        yield
    except BaseException as exc:
        caught = exc
        raise
    finally:
        elapsed = time.perf_counter() - started
        record = {
            "stage": stage,
            "display_name": label,
            "record_kind": record_kind,
            "elapsed_seconds": _round_seconds(elapsed),
            "success": caught is None,
            "error": _error_text(caught) if caught is not None else None,
            "metadata": details,
        }
        if sink is not None:
            try:
                sink(record)
            except Exception as timing_exc:
                print(f"[TIMER WARNING] 计时记录写入失败: {_error_text(timing_exc)}", flush=True)
        print(
            f"[TIMER END] {label} | {elapsed:.2f} 秒 | {elapsed / 60.0:.2f} 分钟"
            f" | success={caught is None}",
            flush=True,
        )


def empty_kv_cache_stats() -> dict[str, Any]:
    return {
        "calls": 0,
        "total_seconds": 0.0,
        "average_seconds": 0.0,
        "min_seconds": None,
        "max_seconds": 0.0,
        "failures": 0,
    }


def normalize_kv_cache_stats(value: dict[str, Any] | None) -> dict[str, Any]:
    source = value or {}
    calls = max(0, int(source.get("calls") or 0))
    total = _round_seconds(source.get("total_seconds"))
    minimum = source.get("min_seconds")
    return {
        "calls": calls,
        "total_seconds": total,
        "average_seconds": _round_seconds(total / calls if calls else 0.0),
        "min_seconds": _round_seconds(minimum) if minimum is not None and calls else None,
        "max_seconds": _round_seconds(source.get("max_seconds")),
        "failures": max(0, int(source.get("failures") or 0)),
    }


def add_kv_cache_stats(*values: dict[str, Any] | None) -> dict[str, Any]:
    valid = [normalize_kv_cache_stats(value) for value in values]
    calls = sum(item["calls"] for item in valid)
    total = sum(item["total_seconds"] for item in valid)
    minima = [item["min_seconds"] for item in valid if item["min_seconds"] is not None]
    return normalize_kv_cache_stats(
        {
            "calls": calls,
            "total_seconds": total,
            "min_seconds": min(minima) if minima else None,
            "max_seconds": max((item["max_seconds"] for item in valid), default=0.0),
            "failures": sum(item["failures"] for item in valid),
        }
    )


class PipelineMetrics:
    def __init__(
        self,
        path: Path,
        *,
        mode: str,
        config: dict[str, Any],
        run_id: str | None = None,
        started_counter: float | None = None,
    ) -> None:
        self.path = Path(path).resolve()
        self._lock = threading.RLock()
        self._started_counter = time.perf_counter() if started_counter is None else started_counter
        self._stage_started: dict[str, float] = {}
        self._kv_cache_by_context = {
            context: empty_kv_cache_stats() for context in KV_CACHE_CONTEXTS
        }
        self.payload: dict[str, Any] = {
            "run_id": run_id or uuid.uuid4().hex,
            "mode": mode,
            "status": "running",
            "started_at": utc_now(),
            "updated_at": utc_now(),
            "elapsed_seconds": 0.0,
            "config": dict(config),
            "totals": empty_counters(),
            "stages": [],
            "timing": {
                "pipeline_elapsed_seconds": 0.0,
                "untracked_seconds": 0.0,
                "stage_summary": {},
                "detail_summary": {},
                "kv_cache_detail": {},
                "slowest_papers": [],
                "slowest_themes": [],
                "records": [],
            },
        }
        self.flush()

    def _recompute(self) -> None:
        self.payload["updated_at"] = utc_now()
        self.payload["elapsed_seconds"] = _round_seconds(time.perf_counter() - self._started_counter)
        self.payload["totals"] = add_counters(
            *(stage.get("counters") for stage in self.payload["stages"])
        )
        self._recompute_timing()

    @staticmethod
    def _summarize_records(
        records: list[dict[str, Any]],
        pipeline_elapsed: float,
    ) -> dict[str, Any]:
        durations = [float(record.get("elapsed_seconds") or 0.0) for record in records]
        total = sum(durations)
        count = len(records)
        return {
            "total_seconds": _round_seconds(total),
            "count": count,
            "average_seconds": _round_seconds(total / count if count else 0.0),
            "min_seconds": _round_seconds(min(durations)) if durations else 0.0,
            "max_seconds": _round_seconds(max(durations)) if durations else 0.0,
            "failure_count": sum(not bool(record.get("success")) for record in records),
            "percentage_of_pipeline": round(total / pipeline_elapsed * 100.0, 2)
            if pipeline_elapsed > 0
            else 0.0,
        }

    def _recompute_timing(self) -> None:
        timing = self.payload.setdefault("timing", {})
        records = timing.setdefault("records", [])
        pipeline_elapsed = float(self.payload.get("elapsed_seconds") or 0.0)
        summary: dict[str, dict[str, Any]] = {}

        for stage, display_name in TIMING_STAGE_NAMES.items():
            stage_records = [record for record in records if record.get("stage") == stage]
            if stage == "single_extraction":
                phase_records = [
                    record for record in stage_records if record.get("record_kind") == "phase"
                ]
                paper_records = [
                    record for record in stage_records if record.get("record_kind") == "paper"
                ]
                phase = self._summarize_records(phase_records, pipeline_elapsed)
                papers = self._summarize_records(paper_records, pipeline_elapsed)
                wall_seconds = phase["total_seconds"]
                work_seconds = papers["total_seconds"]
                summary[stage] = {
                    "display_name": display_name,
                    "total_seconds": wall_seconds,
                    "wall_seconds": wall_seconds,
                    "paper_work_seconds": work_seconds,
                    "count": papers["count"],
                    "average_seconds": papers["average_seconds"],
                    "min_seconds": papers["min_seconds"],
                    "max_seconds": papers["max_seconds"],
                    "failure_count": papers["failure_count"],
                    "phase_failure_count": phase["failure_count"],
                    "percentage_of_pipeline": round(
                        wall_seconds / pipeline_elapsed * 100.0, 2
                    )
                    if pipeline_elapsed > 0
                    else 0.0,
                    "effective_parallelism": round(work_seconds / wall_seconds, 2)
                    if wall_seconds > 0
                    else 0.0,
                }
                continue

            stage_summary = self._summarize_records(stage_records, pipeline_elapsed)
            stage_summary["display_name"] = display_name
            summary[stage] = stage_summary

        main_total = sum(float(item.get("total_seconds") or 0.0) for item in summary.values())
        timing["pipeline_elapsed_seconds"] = _round_seconds(pipeline_elapsed)
        timing["untracked_seconds"] = _round_seconds(max(0.0, pipeline_elapsed - main_total))
        timing["stage_summary"] = summary
        detail_summary: dict[str, dict[str, Any]] = {}
        detail_stages = sorted(
            {
                str(record.get("stage") or "")
                for record in records
                if str(record.get("stage") or "") not in TIMING_STAGE_NAMES
            }
        )
        for stage in detail_stages:
            stage_records = [record for record in records if record.get("stage") == stage]
            detail = self._summarize_records(stage_records, pipeline_elapsed)
            detail["display_name"] = next(
                (
                    str(record.get("display_name") or stage)
                    for record in stage_records
                    if record.get("display_name")
                ),
                stage,
            )
            detail_summary[stage] = detail
        timing["detail_summary"] = detail_summary

        papers = [
            record
            for record in records
            if record.get("stage") == "single_extraction"
            and record.get("record_kind") == "paper"
        ]
        themes = [record for record in records if record.get("stage") == "theme_synonym"]
        timing["slowest_papers"] = sorted(
            papers, key=lambda item: float(item.get("elapsed_seconds") or 0.0), reverse=True
        )[:10]
        timing["slowest_themes"] = sorted(
            themes, key=lambda item: float(item.get("elapsed_seconds") or 0.0), reverse=True
        )[:10]

        by_context = {
            context: normalize_kv_cache_stats(stats)
            for context, stats in self._kv_cache_by_context.items()
        }
        paper_denominator = float(summary["single_extraction"].get("paper_work_seconds") or 0.0)
        synonym_denominator = float(summary["theme_synonym"].get("total_seconds") or 0.0) + float(
            summary["cross_theme_synonym"].get("total_seconds") or 0.0
        )
        by_context["single_extraction"]["percentage_of_parent_time"] = round(
            by_context["single_extraction"]["total_seconds"] / paper_denominator * 100.0, 2
        ) if paper_denominator > 0 else 0.0
        by_context["entities_synonym"]["percentage_of_parent_time"] = round(
            by_context["entities_synonym"]["total_seconds"] / synonym_denominator * 100.0, 2
        ) if synonym_denominator > 0 else 0.0
        all_kv = add_kv_cache_stats(*by_context.values())
        all_kv["by_context"] = by_context
        timing["kv_cache_detail"] = all_kv

    def flush(self) -> None:
        with self._lock:
            self._recompute()
            atomic_write_json(self.path, self.payload)

    def begin_stage(self, name: str, scope: str = "") -> str:
        stage_id = uuid.uuid4().hex
        stage = {
            "id": stage_id,
            "name": name,
            "scope": scope,
            "status": "running",
            "started_at": utc_now(),
            "finished_at": "",
            "elapsed_seconds": 0.0,
            "counters": empty_counters(),
        }
        with self._lock:
            self.payload["stages"].append(stage)
            self._stage_started[stage_id] = time.perf_counter()
            self.flush()
        return stage_id

    def _stage(self, stage_id: str) -> dict[str, Any]:
        for stage in self.payload["stages"]:
            if stage["id"] == stage_id:
                return stage
        raise KeyError(stage_id)

    def update_stage(
        self,
        stage_id: str,
        counters: dict[str, Any],
        *,
        details: dict[str, Any] | None = None,
        flush: bool = True,
    ) -> None:
        with self._lock:
            stage = self._stage(stage_id)
            stage["counters"] = normalize_counters(counters)
            started = self._stage_started.get(stage_id, self._started_counter)
            stage["elapsed_seconds"] = _round_seconds(time.perf_counter() - started)
            if details:
                stage.setdefault("details", {}).update(details)
            if flush:
                self.flush()

    def finish_stage(
        self,
        stage_id: str,
        counters: dict[str, Any] | None = None,
        *,
        status: str = "completed",
        details: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            stage = self._stage(stage_id)
            if counters is not None:
                stage["counters"] = normalize_counters(counters)
            stage["status"] = status
            stage["finished_at"] = utc_now()
            started = self._stage_started.pop(stage_id, self._started_counter)
            stage["elapsed_seconds"] = _round_seconds(time.perf_counter() - started)
            if details:
                stage.setdefault("details", {}).update(details)
            self.flush()
            counters_out = stage["counters"]
            print(
                "[metrics] {name}{scope}: {seconds:.1f}s requests={requests} "
                "attempts={attempts} cache_hits={cache_hits} tokens={tokens}".format(
                    name=stage["name"],
                    scope=f"[{stage['scope']}]" if stage["scope"] else "",
                    seconds=stage["elapsed_seconds"],
                    requests=counters_out["logical_requests"],
                    attempts=counters_out["http_attempts"],
                    cache_hits=counters_out["cache_hits"],
                    tokens=counters_out["total_tokens"],
                ),
                flush=True,
            )

    def add_completed_stage(
        self,
        name: str,
        *,
        elapsed_seconds: float,
        counters: dict[str, Any] | None = None,
        scope: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        stage_id = self.begin_stage(name, scope)
        with self._lock:
            self._stage_started[stage_id] = time.perf_counter() - max(0.0, elapsed_seconds)
        self.finish_stage(stage_id, counters, details=details)

    def add_timing_record(self, record: dict[str, Any], *, flush: bool = True) -> None:
        with self._lock:
            self.payload.setdefault("timing", {}).setdefault("records", []).append(
                json.loads(json.dumps(record, ensure_ascii=False))
            )
            if flush:
                self.flush()

    @contextmanager
    def timed_stage(
        self,
        stage: str,
        *,
        display_name: str | None = None,
        record_kind: str = "stage",
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[None]:
        with capture_timing_record(
            stage,
            display_name=display_name,
            record_kind=record_kind,
            metadata=metadata,
            sink=self.add_timing_record,
        ):
            yield

    def add_kv_cache_detail(
        self,
        context: str,
        stats: dict[str, Any] | None,
        *,
        flush: bool = True,
    ) -> None:
        if context not in self._kv_cache_by_context:
            raise ValueError(f"unknown KV cache timing context: {context}")
        with self._lock:
            self._kv_cache_by_context[context] = add_kv_cache_stats(
                self._kv_cache_by_context[context], stats
            )
            if flush:
                self.flush()

    def set_kv_cache_detail(
        self,
        context: str,
        stats: dict[str, Any] | None,
        *,
        flush: bool = True,
    ) -> None:
        if context not in self._kv_cache_by_context:
            raise ValueError(f"unknown KV cache timing context: {context}")
        with self._lock:
            self._kv_cache_by_context[context] = normalize_kv_cache_stats(stats)
            if flush:
                self.flush()

    def finish(self, status: str, error: str = "") -> None:
        with self._lock:
            for stage in self.payload["stages"]:
                if stage.get("status") == "running":
                    stage["status"] = "failed" if status == "failed" else status
                    stage["finished_at"] = utc_now()
                    started = self._stage_started.pop(stage["id"], self._started_counter)
                    stage["elapsed_seconds"] = _round_seconds(time.perf_counter() - started)
            self.payload["status"] = status
            self.payload["finished_at"] = utc_now()
            if error:
                self.payload["error"] = error
            self.flush()
            snapshot = json.loads(json.dumps(self.payload, ensure_ascii=False))
        self.print_timing_report(snapshot)

    @staticmethod
    def print_timing_report(payload: dict[str, Any]) -> None:
        timing = payload.get("timing") or {}
        summary = timing.get("stage_summary") or {}
        pipeline_elapsed = float(timing.get("pipeline_elapsed_seconds") or 0.0)
        print("=" * 96, flush=True)
        print("完整流程运行时间统计", flush=True)
        print("=" * 96, flush=True)
        print(
            f"状态: {payload.get('status', '')} | 完整流程实际耗时: "
            f"{pipeline_elapsed:.2f} 秒 ({pipeline_elapsed / 60.0:.2f} 分钟)",
            flush=True,
        )
        print("主阶段（按真实墙钟时间从高到低）", flush=True)
        for item in sorted(
            summary.values(),
            key=lambda value: float(value.get("total_seconds") or 0.0),
            reverse=True,
        ):
            print(
                f"  {item.get('display_name', '')}: "
                f"{float(item.get('total_seconds') or 0.0):.2f} 秒 | "
                f"次数={int(item.get('count') or 0)} | "
                f"平均={float(item.get('average_seconds') or 0.0):.2f} 秒 | "
                f"占比={float(item.get('percentage_of_pipeline') or 0.0):.2f}% | "
                f"失败={int(item.get('failure_count') or 0)}",
                flush=True,
            )
        paper = summary.get("single_extraction") or {}
        if paper.get("count"):
            print(
                "  论文抽取双口径: "
                f"墙钟={float(paper.get('wall_seconds') or 0.0):.2f} 秒 | "
                f"工作量合计={float(paper.get('paper_work_seconds') or 0.0):.2f} 秒 | "
                f"有效并行度={float(paper.get('effective_parallelism') or 0.0):.2f}",
                flush=True,
            )
        print(
            f"未单独归类时间: {float(timing.get('untracked_seconds') or 0.0):.2f} 秒",
            flush=True,
        )

        slowest_papers = timing.get("slowest_papers") or []
        if slowest_papers:
            print("耗时最长的 10 篇论文", flush=True)
            for index, record in enumerate(slowest_papers, start=1):
                metadata = record.get("metadata") or {}
                print(
                    f"  {index}. {float(record.get('elapsed_seconds') or 0.0):.2f} 秒 | "
                    f"theme={metadata.get('theme', '')} | paper={metadata.get('paper_index', '')} | "
                    f"title={metadata.get('title', '')}",
                    flush=True,
                )
        slowest_themes = timing.get("slowest_themes") or []
        if slowest_themes:
            print("耗时最长的主题内同义词归并", flush=True)
            for index, record in enumerate(slowest_themes, start=1):
                metadata = record.get("metadata") or {}
                print(
                    f"  {index}. {float(record.get('elapsed_seconds') or 0.0):.2f} 秒 | "
                    f"theme={metadata.get('theme', '')}",
                    flush=True,
                )

        kv = timing.get("kv_cache_detail") or {}
        if kv.get("calls"):
            print("KV Cache 清理明细（已包含在父阶段，不重复加总）", flush=True)
            print(
                f"  总计: 调用={int(kv.get('calls') or 0)} | "
                f"耗时={float(kv.get('total_seconds') or 0.0):.2f} 秒 | "
                f"平均={float(kv.get('average_seconds') or 0.0):.2f} 秒 | "
                f"失败={int(kv.get('failures') or 0)}",
                flush=True,
            )
            for context, detail in (kv.get("by_context") or {}).items():
                print(
                    f"  {context}: 调用={int(detail.get('calls') or 0)} | "
                    f"耗时={float(detail.get('total_seconds') or 0.0):.2f} 秒 | "
                    f"占父阶段={float(detail.get('percentage_of_parent_time') or 0.0):.2f}%",
                    flush=True,
                )
        print("=" * 96, flush=True)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._recompute()
            return json.loads(json.dumps(self.payload))
