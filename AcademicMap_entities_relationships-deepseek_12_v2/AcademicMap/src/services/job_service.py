from __future__ import annotations

from pathlib import Path
from typing import Any

from werkzeug.utils import secure_filename

from src.incremental_jobs import load_json, log_tail


def public_job(manager, job: dict[str, Any], include_log: bool = False) -> dict[str, Any]:
    item = {key: value for key, value in job.items() if key not in {"pid", "requested_action"}}
    if include_log:
        item["log_tail"] = log_tail(manager.job_log_path(job["id"]))
    performance = load_json(manager.job_metrics_path(job["id"]), {}) or {}
    if isinstance(performance, dict) and performance:
        item["performance"] = performance
    if job.get("status") == "queued":
        queued = [entry for entry in manager.store.list_jobs(limit=10000) if entry.get("status") == "queued"]
        item["queue_position"] = next(
            (index for index, entry in enumerate(reversed(queued), start=1) if entry["id"] == job["id"]),
            None,
        )
    return item


def save_upload_files(request, manager, job_id: str, max_upload_files: int) -> tuple[list[dict[str, Any]], Path]:
    uploaded = request.files.getlist("files")
    if not uploaded or all(not file.filename for file in uploaded):
        raise ValueError("Select at least one TXT or JSON file")
    if len(uploaded) > max_upload_files:
        raise ValueError(f"At most {max_upload_files} files are allowed per job")
    upload_dir = manager.job_upload_path(job_id)
    upload_dir.mkdir(parents=True, exist_ok=False)
    metadata: list[dict[str, Any]] = []
    used_names: set[str] = set()
    for index, file in enumerate(uploaded, start=1):
        original = Path(file.filename or "").name
        safe_name = secure_filename(original)
        if not safe_name:
            raise ValueError(f"Invalid filename: {original!r}")
        suffix = Path(safe_name).suffix.lower()
        if suffix not in {".txt", ".json"}:
            raise ValueError(f"Unsupported file type: {original}")
        candidate = safe_name
        if candidate.casefold() in used_names:
            candidate = f"{Path(safe_name).stem}-{index}{suffix}"
        used_names.add(candidate.casefold())
        destination = upload_dir / candidate
        file.save(destination)
        destination.read_text(encoding="utf-8")
        metadata.append({"name": candidate, "original_name": original, "size": destination.stat().st_size})
    return metadata, upload_dir
