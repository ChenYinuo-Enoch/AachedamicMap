from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


TERMINAL_STATUSES = {"published", "rejected", "cancelled", "failed"}
ACTIVE_STATUSES = {
    "validating",
    "staging",
    "running",
    "validating_result",
    "awaiting_approval",
    "publishing",
    "cancelling",
}
STATUS_VALUES = {
    "queued",
    *ACTIVE_STATUSES,
    *TERMINAL_STATUSES,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: Any) -> None:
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


def load_json(path: Path, fallback: Any = None) -> Any:
    if not path.is_file():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def process_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


class JobStore:
    def __init__(self, runtime_root: Path):
        self.runtime_root = Path(runtime_root).resolve()
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.runtime_root / "jobs.sqlite3"
        self.jobs_root = self.runtime_root / "jobs"
        self.releases_root = self.runtime_root / "releases"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.releases_root.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _init_db(self) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    phase TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    default_year INTEGER NOT NULL,
                    base_release_id TEXT NOT NULL,
                    release_id TEXT,
                    pid INTEGER,
                    exit_code INTEGER,
                    requested_action TEXT NOT NULL DEFAULT '',
                    publish_view TEXT NOT NULL DEFAULT 'baseline',
                    error TEXT NOT NULL DEFAULT '',
                    files_json TEXT NOT NULL DEFAULT '[]',
                    validation_json TEXT NOT NULL DEFAULT '{}',
                    report_json TEXT NOT NULL DEFAULT '{}',
                    retry_of TEXT,
                    published_at TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at)"
            )
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(jobs)").fetchall()
            }
            if "publish_view" not in columns:
                connection.execute(
                    "ALTER TABLE jobs ADD COLUMN publish_view TEXT NOT NULL DEFAULT 'baseline'"
                )

    @staticmethod
    def _decode(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        item = dict(row)
        for key in ("files_json", "validation_json", "report_json"):
            target = key.removesuffix("_json")
            try:
                item[target] = json.loads(item.pop(key) or ("[]" if target == "files" else "{}"))
            except json.JSONDecodeError:
                item[target] = [] if target == "files" else {}
                item.pop(key, None)
        return item

    def create_job(
        self,
        *,
        job_id: str,
        default_year: int,
        base_release_id: str,
        files: list[dict[str, Any]],
        validation: dict[str, Any],
        retry_of: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO jobs (
                    id, status, phase, created_at, updated_at, default_year,
                    base_release_id, files_json, validation_json, retry_of
                ) VALUES (?, 'queued', 'queued', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    now,
                    now,
                    int(default_year),
                    base_release_id,
                    json.dumps(files, ensure_ascii=False),
                    json.dumps(validation, ensure_ascii=False),
                    retry_of,
                ),
            )
        return self.get_job(job_id) or {}

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._decode(row)

    def list_jobs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [self._decode(row) or {} for row in rows]

    def list_jobs_by_status(self, statuses: Iterable[str]) -> list[dict[str, Any]]:
        values = list(statuses)
        if not values:
            return []
        marks = ",".join("?" for _ in values)
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM jobs WHERE status IN ({marks}) ORDER BY created_at", values
            ).fetchall()
        return [self._decode(row) or {} for row in rows]

    def update_job(self, job_id: str, **changes: Any) -> dict[str, Any]:
        allowed = {
            "status",
            "phase",
            "release_id",
            "pid",
            "exit_code",
            "requested_action",
            "publish_view",
            "error",
            "report_json",
            "published_at",
            "base_release_id",
        }
        columns: list[str] = []
        values: list[Any] = []
        for key, value in changes.items():
            if key not in allowed:
                raise ValueError(f"Unsupported job field: {key}")
            if key == "status" and value not in STATUS_VALUES:
                raise ValueError(f"Unsupported job status: {value}")
            if key == "report_json" and not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            columns.append(f"{key} = ?")
            values.append(value)
        columns.append("updated_at = ?")
        values.append(utc_now())
        values.append(job_id)
        with self.connect() as connection:
            connection.execute(
                f"UPDATE jobs SET {', '.join(columns)} WHERE id = ?", values
            )
        return self.get_job(job_id) or {}

    def request_action(
        self,
        job_id: str,
        action: str,
        *,
        publish_view: str = "baseline",
    ) -> dict[str, Any]:
        if action not in {"publish", "reject", "cancel"}:
            raise ValueError(f"Unsupported action: {action}")
        job = self.get_job(job_id)
        if not job:
            raise KeyError(job_id)
        if action in {"publish", "reject"} and job["status"] != "awaiting_approval":
            raise ValueError("Job is not awaiting approval")
        if action == "publish" and publish_view not in {"baseline", "constrained"}:
            raise ValueError("publish view must be baseline or constrained")
        if action == "cancel" and job["status"] not in {"queued", "validating", "staging", "running"}:
            raise ValueError("Job cannot be cancelled in its current state")
        status = "cancelling" if action == "cancel" and job["status"] != "queued" else job["status"]
        if action == "cancel" and job["status"] == "queued":
            status = "cancelled"
        changes: dict[str, Any] = {
            "requested_action": action,
            "status": status,
            "phase": status,
        }
        if action == "publish":
            changes["publish_view"] = publish_view
        return self.update_job(job_id, **changes)

    def claim_next_job(self) -> dict[str, Any] | None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            blocker = connection.execute(
                "SELECT id FROM jobs WHERE status IN ({}) LIMIT 1".format(
                    ",".join("?" for _ in ACTIVE_STATUSES)
                ),
                tuple(ACTIVE_STATUSES),
            ).fetchone()
            if blocker:
                return None
            row = connection.execute(
                "SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if not row:
                return None
            now = utc_now()
            connection.execute(
                "UPDATE jobs SET status = 'validating', phase = 'validating', updated_at = ? WHERE id = ?",
                (now, row["id"]),
            )
        return self.get_job(row["id"])

    def delete_job(self, job_id: str) -> None:
        with self.connect() as connection:
            connection.execute("DELETE FROM jobs WHERE id = ?", (job_id,))


class ReleaseManager:
    def __init__(self, project_root: Path, runtime_root: Path, bundle_path: Path):
        self.project_root = Path(project_root).resolve()
        self.runtime_root = Path(runtime_root).resolve()
        self.bundle_path = Path(bundle_path).resolve()
        self.store = JobStore(self.runtime_root)
        self.pointer_path = self.runtime_root / "current_release.json"
        self.journal_path = self.runtime_root / "publish_journal.json"
        self.publish_lock_path = self.runtime_root / "publish.lock"
        self.bootstrap_lock_path = self.runtime_root / "bootstrap.lock"

    @property
    def canonical_structured(self) -> Path:
        return self.project_root / "AcademicMap" / "data" / "processed" / "structured_output.json"

    @property
    def canonical_outputs(self) -> Path:
        return self.project_root / "AcademicMap" / "outputs"

    @property
    def canonical_runs(self) -> Path:
        return self.project_root / "runs" / "by_top_theme"

    def release_path(self, release_id: str) -> Path:
        return self.store.releases_root / release_id

    def job_path(self, job_id: str) -> Path:
        return self.store.jobs_root / job_id

    def job_upload_path(self, job_id: str) -> Path:
        return self.job_path(job_id) / "uploads"

    def job_input_path(self, job_id: str) -> Path:
        return self.job_path(job_id) / "input"

    def job_release_path(self, job_id: str) -> Path:
        return self.job_path(job_id) / "release"

    def job_log_path(self, job_id: str) -> Path:
        return self.job_path(job_id) / "pipeline.log"

    def job_report_path(self, job_id: str) -> Path:
        return self.job_path(job_id) / "report.json"

    def job_metrics_path(self, job_id: str) -> Path:
        return self.job_path(job_id) / "pipeline_metrics.json"

    def _copy_canonical_state(self, target: Path) -> None:
        if not self.canonical_structured.is_file():
            raise FileNotFoundError(f"Missing structured output: {self.canonical_structured}")
        if not self.canonical_outputs.is_dir():
            raise FileNotFoundError(f"Missing outputs directory: {self.canonical_outputs}")
        if not self.canonical_runs.is_dir():
            raise FileNotFoundError(f"Missing run directory: {self.canonical_runs}")
        structured_target = target / "AcademicMap" / "data" / "processed" / "structured_output.json"
        structured_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.canonical_structured, structured_target)
        shutil.copytree(self.canonical_outputs, target / "AcademicMap" / "outputs", dirs_exist_ok=True)
        shutil.copytree(self.canonical_runs, target / "runs" / "by_top_theme", dirs_exist_ok=True)

    def bootstrap(self) -> dict[str, Any]:
        current = load_json(self.pointer_path, None)
        if current:
            return current
        deadline = time.time() + 60
        while True:
            try:
                fd = os.open(self.bootstrap_lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode("ascii"))
                os.close(fd)
                break
            except FileExistsError:
                current = load_json(self.pointer_path, None)
                if current:
                    return current
                try:
                    owner_pid = int(self.bootstrap_lock_path.read_text(encoding="ascii").strip())
                except (OSError, ValueError):
                    owner_pid = 0
                if not process_alive(owner_pid):
                    self.bootstrap_lock_path.unlink(missing_ok=True)
                    continue
                if time.time() >= deadline:
                    raise TimeoutError("Timed out waiting for initial release creation")
                time.sleep(0.2)
        try:
            current = load_json(self.pointer_path, None)
            if current:
                return current
            release_id = (
                f"bootstrap-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-"
                f"{uuid.uuid4().hex[:8]}"
            )
            destination = self.release_path(release_id)
            destination.mkdir(parents=True, exist_ok=False)
            self._copy_canonical_state(destination)
            pointer = {
                "release_id": release_id,
                "previous_release_id": "",
                "published_at": utc_now(),
            }
            atomic_write_json(self.pointer_path, pointer)
            return pointer
        finally:
            self.bootstrap_lock_path.unlink(missing_ok=True)

    def current_pointer(self) -> dict[str, Any]:
        return self.bootstrap()

    def current_release_id(self) -> str:
        return str(self.current_pointer().get("release_id") or "")

    def current_release_path(self) -> Path:
        release_id = self.current_release_id()
        path = self.release_path(release_id)
        if not path.is_dir():
            raise FileNotFoundError(f"Active release is missing: {path}")
        return path

    def active_bundle_path(self) -> Path:
        path = self.current_release_path() / "AcademicMap" / "outputs" / "unified_academic_map_bundle.json"
        if path.is_file():
            return path
        return self.bundle_path

    def stage_job(self, job_id: str, base_release_id: str) -> Path:
        if base_release_id != self.current_release_id():
            raise RuntimeError("The active release changed before this job started")
        source = self.release_path(base_release_id)
        target = self.job_release_path(job_id)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        return target

    def preview_bundle_path(self, job_id: str, view: str = "baseline") -> Path:
        outputs = self.job_release_path(job_id) / "AcademicMap" / "outputs"
        if view == "constrained":
            return outputs / "constraints" / "candidate_unified_bundle.json"
        if view != "baseline":
            raise ValueError(f"Unsupported preview view: {view}")
        preserved_baseline = outputs / "constraints" / "baseline_unified_bundle.json"
        if preserved_baseline.is_file():
            return preserved_baseline
        return outputs / "unified_academic_map_bundle.json"

    @contextmanager
    def publish_lock(self):
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.publish_lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError("Another publish operation is in progress") from exc
        try:
            os.write(fd, str(os.getpid()).encode("ascii"))
            os.close(fd)
            yield
        finally:
            self.publish_lock_path.unlink(missing_ok=True)

    def _sync_file(self, source: Path, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.next")
        shutil.copy2(source, temp)
        os.replace(temp, target)

    def _sync_outputs(self, source_dir: Path) -> None:
        self._sync_directory(source_dir, self.canonical_outputs, "outputs", "outputs")

    def _sync_runs(self, source_dir: Path, job_id: str) -> None:
        self._sync_directory(source_dir, self.canonical_runs, job_id, "by_top_theme")

    def _sync_directory(self, source_dir: Path, target_dir: Path, job_id: str, label: str) -> None:
        parent = target_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        next_dir = parent / f".{label}.next-{job_id}"
        backup_dir = self.runtime_root / "publish_backups" / f"{job_id}-{label}"
        if next_dir.exists():
            shutil.rmtree(next_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.copytree(source_dir, next_dir)
        backup_dir.parent.mkdir(parents=True, exist_ok=True)
        if target_dir.exists():
            os.replace(target_dir, backup_dir)
        try:
            os.replace(next_dir, target_dir)
        except Exception:
            if backup_dir.exists() and not target_dir.exists():
                os.replace(backup_dir, target_dir)
            raise

    def sync_canonical(self, release: Path, job_id: str) -> None:
        structured = release / "AcademicMap" / "data" / "processed" / "structured_output.json"
        outputs = release / "AcademicMap" / "outputs"
        runs = release / "runs" / "by_top_theme"
        self._sync_file(structured, self.canonical_structured)
        self._sync_directory(outputs, self.canonical_outputs, job_id, "outputs")
        self._sync_runs(runs, job_id)

    def _remove_publish_backups(self, job_id: str) -> None:
        for label in ("outputs", "by_top_theme"):
            shutil.rmtree(
                self.runtime_root / "publish_backups" / f"{job_id}-{label}",
                ignore_errors=True,
            )

    @staticmethod
    def _activate_release_view(release: Path, view: str) -> None:
        if view not in {"baseline", "constrained"}:
            raise ValueError(f"Unsupported publish view: {view}")
        outputs = release / "AcademicMap" / "outputs"
        constraints = outputs / "constraints"
        if view == "baseline":
            baseline_bundle = constraints / "baseline_unified_bundle.json"
            if baseline_bundle.is_file():
                shutil.copy2(
                    baseline_bundle,
                    outputs / "unified_academic_map_bundle.json",
                )
            atomic_write_json(
                constraints / "published_view.json",
                {"view": "baseline", "activated_at": utc_now()},
            )
            return
        candidate_bundle = constraints / "candidate_unified_bundle.json"
        if not candidate_bundle.is_file():
            raise FileNotFoundError(
                f"Constrained candidate bundle is missing: {candidate_bundle}"
            )
        shutil.copy2(candidate_bundle, outputs / "unified_academic_map_bundle.json")
        candidate_cross = constraints / "candidate_cross_bundle.json"
        cross_theme_bundle = (
            release / "runs" / "by_top_theme" / "_cross_theme" / "frontend_bundle.json"
        )
        if candidate_cross.is_file() and cross_theme_bundle.parent.is_dir():
            shutil.copy2(candidate_cross, cross_theme_bundle)
        atomic_write_json(
            constraints / "published_view.json",
            {"view": "constrained", "activated_at": utc_now()},
        )

    def publish(self, job: dict[str, Any], *, view: str = "baseline") -> str:
        with self.publish_lock():
            current = self.current_pointer()
            base_release_id = str(job.get("base_release_id") or "")
            if current.get("release_id") != base_release_id:
                raise RuntimeError("This preview is stale because the active release has changed")

            source = self.job_release_path(job["id"])
            if not source.is_dir():
                raise FileNotFoundError(f"Candidate release is missing: {source}")
            release_id = str(job.get("release_id") or f"release-{job['id']}")
            final_release = self.release_path(release_id)
            temp_release = final_release.with_name(f".{release_id}.next")
            if temp_release.exists():
                shutil.rmtree(temp_release)
            if final_release.exists():
                shutil.rmtree(final_release)
            shutil.copytree(source, temp_release)
            self._activate_release_view(temp_release, view)
            os.replace(temp_release, final_release)

            journal = {
                "job_id": job["id"],
                "base_release_id": base_release_id,
                "release_id": release_id,
                "publish_view": view,
                "phase": "syncing_canonical",
                "started_at": utc_now(),
            }
            atomic_write_json(self.journal_path, journal)
            try:
                self.sync_canonical(final_release, job["id"])
                journal["phase"] = "switching_pointer"
                atomic_write_json(self.journal_path, journal)
                pointer = {
                    "release_id": release_id,
                    "previous_release_id": base_release_id,
                    "published_at": utc_now(),
                }
                atomic_write_json(self.pointer_path, pointer)
                self.journal_path.unlink(missing_ok=True)
                self._remove_publish_backups(job["id"])
            except Exception:
                base_release = self.release_path(base_release_id)
                if base_release.is_dir():
                    rollback_id = f"rollback-{job['id']}"
                    self.sync_canonical(base_release, rollback_id)
                    self._remove_publish_backups(rollback_id)
                raise
            return release_id

    def recover_publish(self) -> None:
        if self.publish_lock_path.is_file():
            try:
                owner_pid = int(self.publish_lock_path.read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                owner_pid = 0
            if process_alive(owner_pid):
                return
            self.publish_lock_path.unlink(missing_ok=True)
        journal = load_json(self.journal_path, None)
        if not journal:
            return
        with self.publish_lock():
            current = self.current_pointer()
            active_id = str(current.get("release_id") or "")
            active_release = self.release_path(active_id)
            if not active_release.is_dir():
                raise FileNotFoundError(f"Cannot recover publish; active release is missing: {active_release}")
            recovery_id = f"recover-{journal.get('job_id', 'unknown')}"
            self.sync_canonical(active_release, recovery_id)
            self._remove_publish_backups(recovery_id)
            self.journal_path.unlink(missing_ok=True)

    def cleanup(self, limit: int = 10) -> None:
        jobs = self.store.list_jobs(limit=10000)
        pointer = self.current_pointer()
        protected_releases = {
            str(pointer.get("release_id") or ""),
            str(pointer.get("previous_release_id") or ""),
        }
        for job in jobs[limit:]:
            if job["status"] not in TERMINAL_STATUSES:
                continue
            if str(job.get("release_id") or "") in protected_releases:
                continue
            shutil.rmtree(self.job_path(job["id"]), ignore_errors=True)
            release_id = str(job.get("release_id") or "")
            if release_id:
                shutil.rmtree(self.release_path(release_id), ignore_errors=True)
            self.store.delete_job(job["id"])
        retained_release_ids = protected_releases | {
            str(job.get("release_id") or "")
            for job in self.store.list_jobs(limit=10000)
        }
        for release in self.store.releases_root.iterdir():
            if release.is_dir() and release.name not in retained_release_ids:
                shutil.rmtree(release, ignore_errors=True)


def bundle_stats(bundle: dict[str, Any]) -> dict[str, int]:
    quality = bundle.get("quality_report") or {}
    taxonomy = bundle.get("taxonomy_tree") or {}
    return {
        "papers": len(bundle.get("papers") or bundle.get("records") or []),
        "themes": len(taxonomy.get("children") or []),
        "entities": len(bundle.get("entities") or []),
        "relationships": len(bundle.get("relations") or bundle.get("relationships") or []),
        "orphan_entities": int(quality.get("orphan_entity_count") or 0),
        "rejected_relationships": int(quality.get("rejected_relationship_count") or 0),
    }


def validate_upload_directory(
    upload_dir: Path,
    default_year: int,
    active_structured_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from src.io_utils import load_raw_papers

    active_records = load_json(active_structured_path, [])
    if not isinstance(active_records, list):
        raise ValueError("Active structured output is invalid")
    existing_ids = {str(item.get("paper_id") or "") for item in active_records}
    existing_titles = {
        " ".join(str(item.get("title") or "").split()).casefold()
        for item in active_records
        if item.get("title")
    }

    paths = sorted(path for path in upload_dir.iterdir() if path.is_file())
    for path in paths:
        if path.suffix.lower() not in {".txt", ".json"}:
            raise ValueError(f"Unsupported upload type: {path.name}")
    parsed = load_raw_papers(
        str(upload_dir),
        default_year,
        deduplicate=False,
        strict=True,
    )
    counts = Counter(str(paper.get("source_file") or "") for paper in parsed)
    file_reports = [
        {"name": path.name, "paper_count": counts[path.name]}
        for path in paths
    ]
    empty_files = [item["name"] for item in file_reports if not item["paper_count"]]
    if empty_files:
        raise ValueError(f"No valid papers found in: {', '.join(empty_files)}")

    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    for paper in parsed:
        paper_id = str(paper.get("paper_id") or "").strip()
        title = " ".join(str(paper.get("title") or "").split())
        title_key = title.casefold()
        reason = ""
        if not paper_id or not title or not str(paper.get("abstract") or "").strip():
            reason = "missing_required_field"
        elif paper_id in existing_ids:
            reason = "existing_paper_id"
        elif title_key in existing_titles:
            reason = "existing_title"
        elif paper_id in seen_ids:
            reason = "duplicate_upload_paper_id"
        elif title_key in seen_titles:
            reason = "duplicate_upload_title"
        if reason:
            skipped.append({"paper_id": paper_id, "title": title, "reason": reason})
            continue
        seen_ids.add(paper_id)
        seen_titles.add(title_key)
        accepted.append(paper)

    if not accepted:
        raise ValueError("The upload contains no new papers after duplicate checks")

    report = {
        "file_count": len(file_reports),
        "files": file_reports,
        "parsed_paper_count": len(parsed),
        "new_paper_count": len(accepted),
        "skipped_paper_count": len(skipped),
        "skipped": skipped[:100],
    }
    return report, accepted


def _case_duplicate_paths(value: Any, path: str = "$") -> list[str]:
    duplicates: list[str] = []
    if isinstance(value, dict):
        seen: dict[str, str] = {}
        for key, child in value.items():
            lowered = str(key).casefold()
            if lowered in seen and seen[lowered] != key:
                duplicates.append(f"{path}: {seen[lowered]!r} / {key!r}")
            else:
                seen[lowered] = str(key)
            duplicates.extend(_case_duplicate_paths(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            duplicates.extend(_case_duplicate_paths(child, f"{path}[{index}]"))
    return duplicates


def validate_candidate_release(
    release: Path,
    base_release: Path,
    expected_new_count: int,
    *,
    view: str = "baseline",
) -> dict[str, Any]:
    structured_path = release / "AcademicMap" / "data" / "processed" / "structured_output.json"
    taxonomy_path = release / "AcademicMap" / "outputs" / "paper_taxonomy_tree.json"
    if view == "baseline":
        bundle_path = release / "AcademicMap" / "outputs" / "unified_academic_map_bundle.json"
    elif view == "constrained":
        bundle_path = (
            release
            / "AcademicMap"
            / "outputs"
            / "constraints"
            / "candidate_unified_bundle.json"
        )
    else:
        raise ValueError(f"Unsupported validation view: {view}")
    base_bundle_path = base_release / "AcademicMap" / "outputs" / "unified_academic_map_bundle.json"
    for path in (structured_path, taxonomy_path, bundle_path, base_bundle_path):
        if not path.is_file():
            raise ValueError(f"Required result file is missing: {path}")

    structured = load_json(structured_path, [])
    taxonomy = load_json(taxonomy_path, {})
    bundle = load_json(bundle_path, {})
    base_bundle = load_json(base_bundle_path, {})
    if not isinstance(structured, list) or not isinstance(taxonomy, dict) or not isinstance(bundle, dict):
        raise ValueError("Candidate result has an invalid JSON root type")

    structured_ids = [str(item.get("paper_id") or "") for item in structured]
    if not all(structured_ids) or len(structured_ids) != len(set(structured_ids)):
        raise ValueError("Candidate structured output contains missing or duplicate paper IDs")

    base_papers = base_bundle.get("papers") or base_bundle.get("records") or []
    candidate_papers = bundle.get("papers") or bundle.get("records") or []
    if not isinstance(base_papers, list) or not isinstance(candidate_papers, list):
        raise ValueError("Base or candidate bundle papers must be a list")
    bundle_ids = [str(item.get("paper_id") or "") for item in candidate_papers]
    if not all(bundle_ids) or len(bundle_ids) != len(set(bundle_ids)):
        raise ValueError("Candidate bundle contains missing or duplicate paper IDs")
    if set(bundle_ids) != set(structured_ids):
        raise ValueError("Candidate bundle and structured output contain different paper IDs")

    base_count = len(base_papers)
    candidate_count = len(candidate_papers)
    if candidate_count != base_count + int(expected_new_count):
        raise ValueError(
            f"Candidate paper count mismatch: expected {base_count + int(expected_new_count)}, got {candidate_count}"
        )

    entities = bundle.get("entities") or []
    entity_names = {str(item.get("name") or "") for item in entities}
    relationships = bundle.get("relations") or bundle.get("relationships") or []
    valid_paper_ids = set(structured_ids)
    for entity in entities:
        entity_papers = {str(item) for item in entity.get("paper_ids") or []}
        if not entity_papers.issubset(valid_paper_ids):
            raise ValueError(
                f"Entity references unknown paper IDs: {sorted(entity_papers - valid_paper_ids)}"
            )
    self_loops = 0
    missing_sources = 0
    for relation in relationships:
        source = str(relation.get("source") or "")
        target = str(relation.get("target") or "")
        if source.casefold() == target.casefold():
            self_loops += 1
        if source not in entity_names or target not in entity_names:
            raise ValueError(f"Relationship endpoint is missing from entities: {source!r} -> {target!r}")
        relation_papers = {str(item) for item in relation.get("paper_ids") or []}
        if not relation_papers:
            missing_sources += 1
        if not relation_papers.issubset(valid_paper_ids):
            raise ValueError(f"Relationship references unknown paper IDs: {sorted(relation_papers - valid_paper_ids)}")
    if self_loops or missing_sources:
        raise ValueError(f"Quality gate failed: self_loops={self_loops}, relations_without_paper_id={missing_sources}")

    for graph_name in ("classification_graph", "method_graph", "entity_graph"):
        graph = bundle.get(graph_name) or {}
        nodes = graph.get("nodes") or []
        node_ids = [str(node.get("id") or "") for node in nodes]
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

    duplicate_paths = _case_duplicate_paths(bundle)
    if duplicate_paths:
        raise ValueError(f"Case-insensitive duplicate JSON keys found: {duplicate_paths[:3]}")

    base_stats = bundle_stats(base_bundle)
    candidate_stats = bundle_stats(bundle)
    new_ids = sorted(set(structured_ids) - {
        str(item.get("paper_id") or "")
        for item in (base_bundle.get("papers") or base_bundle.get("records") or [])
    })
    report = {
        "validated_view": view,
        "base": base_stats,
        "candidate": candidate_stats,
        "delta": {key: candidate_stats[key] - base_stats.get(key, 0) for key in candidate_stats},
        "new_paper_ids": new_ids,
        "quality_gates": {
            "json_parse": True,
            "unique_paper_ids": True,
            "relationship_sources": True,
            "self_loops": 0,
            "case_duplicate_keys": 0,
            "graph_references": True,
        },
    }
    return report


def pipeline_command(
    project_root: Path,
    release: Path,
    upload_dir: Path,
    default_year: int,
    *,
    metrics_path: Path,
    cache_path: Path,
    paper_workers: int,
    pair_concurrency_min: int,
    pair_concurrency_max: int,
    cache_mode: str,
    pipeline_profile: str = "full",
    constraint_mode: str = "shadow",
    schema_discovery_mode: str = "local",
    constraint_config: Path | None = None,
) -> list[str]:
    outputs = release / "AcademicMap" / "outputs"
    return [
        sys.executable,
        str(project_root / "unified_pipeline.py"),
        "--incremental-raw-dir",
        str(upload_dir),
        "--structured",
        str(release / "AcademicMap" / "data" / "processed" / "structured_output.json"),
        "--academic-bundle",
        str(outputs / "academic_map_bundle.json"),
        "--llm-config",
        str(project_root / "AcademicMap" / "llm_config.json"),
        "--taxonomy-path",
        str(outputs / "paper_taxonomy_tree.json"),
        "--graph-path",
        str(outputs / "knowledge_graph.json"),
        "--csv-path",
        str(outputs / "research_database.csv"),
        "--plot-path",
        str(outputs / "trend_plot.png"),
        "--run-root",
        str(release / "runs" / "by_top_theme"),
        "--output",
        str(outputs / "unified_academic_map_bundle.json"),
        "--default-year",
        str(default_year),
        "--metrics-path",
        str(metrics_path),
        "--synonym-cache",
        str(cache_path),
        "--synonym-cache-mode",
        cache_mode,
        "--paper-workers",
        str(paper_workers),
        "--pair-concurrency-min",
        str(pair_concurrency_min),
        "--pair-concurrency-max",
        str(pair_concurrency_max),
        "--pipeline-profile",
        pipeline_profile,
        "--constraint-mode",
        constraint_mode,
        "--schema-discovery-mode",
        schema_discovery_mode,
        "--constraint-config",
        str(
            constraint_config
            or project_root
            / "methods_relationship_code_2"
            / "kg_constraints"
            / "constraint_config.yaml"
        ),
    ]


def terminate_process_group(pid: int, grace_seconds: float = 8.0) -> None:
    if not process_alive(pid):
        return
    if os.name == "nt":
        os.kill(pid, signal.SIGTERM)
    else:
        os.killpg(pid, signal.SIGTERM)
    deadline = time.time() + grace_seconds
    while time.time() < deadline and process_alive(pid):
        time.sleep(0.25)
    if process_alive(pid):
        if os.name == "nt":
            os.kill(pid, signal.SIGTERM)
        else:
            os.killpg(pid, signal.SIGKILL)


def log_tail(path: Path, max_bytes: int = 24000) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - max_bytes))
        return handle.read().decode("utf-8", errors="replace")


def phase_from_log(text: str) -> str:
    markers = [
        ("[unified] wrote", "building_bundle"),
        ("[constraint] start", "constraint_analysis"),
        ("Step 2", "cross_theme_synonyms"),
        ("incremental top_theme", "entity_relationships"),
        ("[prepare-incremental]", "preparing_themes"),
        ("[academic-incremental] extracting", "academic_extraction"),
    ]
    lowered = text.lower()
    latest = max(
        (
            (lowered.rfind(marker.lower()), phase)
            for marker, phase in markers
            if marker.lower() in lowered
        ),
        default=(-1, "running"),
        key=lambda item: item[0],
    )
    return latest[1]


class IncrementalWorker:
    def __init__(self, project_root: Path, runtime_root: Path, bundle_path: Path, poll_seconds: float = 2.0):
        self.project_root = Path(project_root).resolve()
        self.manager = ReleaseManager(self.project_root, runtime_root, bundle_path)
        self.store = self.manager.store
        self.poll_seconds = poll_seconds
        self.worker_lock = self.manager.runtime_root / "worker.lock"
        self.paper_workers = max(1, int(os.environ.get("ACADEMICMAP_PAPER_WORKERS", "4")))
        self.pair_concurrency_min = max(1, int(os.environ.get("ACADEMICMAP_PAIR_CONCURRENCY_MIN", "4")))
        self.pair_concurrency_max = max(
            self.pair_concurrency_min,
            int(os.environ.get("ACADEMICMAP_PAIR_CONCURRENCY_MAX", "8")),
        )
        self.cache_mode = os.environ.get("ACADEMICMAP_SYNONYM_CACHE_MODE", "use")
        if self.cache_mode not in {"use", "refresh", "off"}:
            raise ValueError(f"Unsupported ACADEMICMAP_SYNONYM_CACHE_MODE: {self.cache_mode}")
        self.constraint_mode = os.environ.get("ACADEMICMAP_CONSTRAINT_MODE", "shadow")
        if self.constraint_mode not in {"off", "shadow", "enforce"}:
            raise ValueError(f"Unsupported ACADEMICMAP_CONSTRAINT_MODE: {self.constraint_mode}")
        self.pipeline_profile = os.environ.get("ACADEMICMAP_PIPELINE_PROFILE", "full")
        if self.pipeline_profile not in {
            "baseline",
            "synonym_only",
            "relation_only",
            "rules",
            "full",
        }:
            raise ValueError(
                f"Unsupported ACADEMICMAP_PIPELINE_PROFILE: {self.pipeline_profile}"
            )
        self.schema_discovery_mode = os.environ.get(
            "ACADEMICMAP_SCHEMA_DISCOVERY_MODE", "local"
        )
        if self.schema_discovery_mode not in {"off", "local", "llm"}:
            raise ValueError(
                "Unsupported ACADEMICMAP_SCHEMA_DISCOVERY_MODE: "
                f"{self.schema_discovery_mode}"
            )

    def acquire_worker_lock(self) -> None:
        if self.worker_lock.is_file():
            try:
                pid = int(self.worker_lock.read_text(encoding="ascii").strip())
            except ValueError:
                pid = 0
            if process_alive(pid):
                raise RuntimeError(f"Another incremental worker is already running with PID {pid}")
            self.worker_lock.unlink(missing_ok=True)
        fd = os.open(self.worker_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode("ascii"))
        os.close(fd)

    def release_worker_lock(self) -> None:
        self.worker_lock.unlink(missing_ok=True)

    def _update_performance_status(self, job_id: str, status: str) -> None:
        path = self.manager.job_metrics_path(job_id)
        performance = load_json(path, {}) or {}
        if not isinstance(performance, dict) or not performance:
            return
        now = utc_now()
        performance["status"] = status
        performance["updated_at"] = now
        if status in {"completed", "failed", "cancelled"}:
            performance["finished_at"] = now
            for stage in performance.get("stages") or []:
                if stage.get("status") == "running":
                    stage["status"] = status
                    stage["finished_at"] = now
        atomic_write_json(path, performance)

    def _append_quality_performance(
        self,
        job: dict[str, Any],
        started_at: str,
        elapsed: float,
        status: str,
    ) -> dict[str, Any]:
        path = self.manager.job_metrics_path(job["id"])
        performance = load_json(path, {}) or {}
        if not isinstance(performance, dict) or not performance:
            return {}
        performance.setdefault("stages", []).append(
            {
                "id": uuid.uuid4().hex,
                "name": "quality_validation",
                "scope": "publish" if job.get("status") == "publishing" else "candidate",
                "status": status,
                "started_at": started_at,
                "finished_at": utc_now(),
                "elapsed_seconds": elapsed,
                "counters": {
                    "logical_requests": 0,
                    "http_attempts": 0,
                    "successful_requests": 0,
                    "retries": 0,
                    "failures": 0,
                    "cache_hits": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }
        )
        performance["updated_at"] = utc_now()
        performance["elapsed_seconds"] = round(
            float(performance.get("elapsed_seconds") or 0) + elapsed,
            3,
        )
        atomic_write_json(path, performance)
        return performance

    def _cancel_if_requested(self, job_id: str) -> bool:
        current = self.store.get_job(job_id)
        if not current or (
            current.get("requested_action") != "cancel"
            and current.get("status") != "cancelling"
        ):
            return False
        self.store.update_job(
            job_id,
            status="cancelled",
            phase="cancelled",
            pid=None,
            requested_action="",
        )
        self._update_performance_status(job_id, "cancelled")
        self.manager.cleanup()
        return True

    def _monitor_pid(self, job: dict[str, Any], pid: int, process: subprocess.Popen | None = None) -> bool:
        log_path = self.manager.job_log_path(job["id"])
        def still_running() -> bool:
            return process.poll() is None if process is not None else process_alive(pid)

        while still_running():
            current = self.store.get_job(job["id"]) or job
            if current.get("requested_action") == "cancel" or current.get("status") == "cancelling":
                terminate_process_group(pid)
                self.store.update_job(
                    job["id"],
                    status="cancelled",
                    phase="cancelled",
                    pid=None,
                    requested_action="",
                )
                self._update_performance_status(job["id"], "cancelled")
                self.manager.cleanup()
                return False
            phase = phase_from_log(log_tail(log_path))
            if phase != current.get("phase"):
                self.store.update_job(job["id"], phase=phase)
            time.sleep(1)
        if process is not None:
            exit_code = process.wait()
            self.store.update_job(job["id"], exit_code=exit_code, pid=None)
            if exit_code != 0:
                raise RuntimeError(f"Incremental pipeline exited with code {exit_code}")
        else:
            self.store.update_job(job["id"], pid=None)
        return True

    def _validate_job_result(
        self,
        job: dict[str, Any],
        *,
        view: str = "baseline",
    ) -> dict[str, Any]:
        started_at = utc_now()
        started = time.monotonic()
        release = self.manager.job_release_path(job["id"])
        base_release = self.manager.release_path(job["base_release_id"])
        expected = int((job.get("validation") or {}).get("new_paper_count") or 0)
        try:
            report = validate_candidate_release(
                release,
                base_release,
                expected,
                view=view,
            )
        except Exception:
            elapsed = round(time.monotonic() - started, 3)
            self._append_quality_performance(job, started_at, elapsed, "failed")
            raise
        elapsed = round(time.monotonic() - started, 3)
        performance = self._append_quality_performance(job, started_at, elapsed, "completed")
        if performance:
            report["performance"] = performance
        constraint_report_path = (
            release
            / "AcademicMap"
            / "outputs"
            / "constraints"
            / "constraint_report.json"
        )
        constraint_report = load_json(constraint_report_path, {}) or {}
        if isinstance(constraint_report, dict) and constraint_report:
            report["constraints"] = constraint_report
        atomic_write_json(self.manager.job_report_path(job["id"]), report)
        return report

    def _run_job(self, job: dict[str, Any], resume: bool = False) -> None:
        job_id = job["id"]
        try:
            if self._cancel_if_requested(job_id):
                return
            if resume:
                pid = int(job.get("pid") or 0)
                if pid and process_alive(pid):
                    if not self._monitor_pid(job, pid):
                        return
            else:
                self.store.update_job(job_id, status="staging", phase="staging", error="")
                release = self.manager.stage_job(job_id, job["base_release_id"])
                if self._cancel_if_requested(job_id):
                    return
                command = pipeline_command(
                    self.project_root,
                    release,
                    self.manager.job_input_path(job_id),
                    int(job["default_year"]),
                    metrics_path=self.manager.job_metrics_path(job_id),
                    cache_path=self.manager.runtime_root / "synonym_decisions.sqlite3",
                    paper_workers=self.paper_workers,
                    pair_concurrency_min=self.pair_concurrency_min,
                    pair_concurrency_max=self.pair_concurrency_max,
                    cache_mode=self.cache_mode,
                    pipeline_profile=self.pipeline_profile,
                    constraint_mode=self.constraint_mode,
                    schema_discovery_mode=self.schema_discovery_mode,
                )
                log_path = self.manager.job_log_path(job_id)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("ab", buffering=0) as log_handle:
                    process = subprocess.Popen(
                        command,
                        cwd=self.project_root,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    self.store.update_job(
                        job_id,
                        status="running",
                        phase="running",
                        pid=process.pid,
                    )
                    if not self._monitor_pid(job, process.pid, process=process):
                        return

            self.store.update_job(job_id, status="validating_result", phase="validating_result")
            current = self.store.get_job(job_id) or job
            report = self._validate_job_result(current)
            release_id = f"release-{job_id}"
            self.store.update_job(
                job_id,
                status="awaiting_approval",
                phase="awaiting_approval",
                release_id=release_id,
                report_json=report,
                requested_action="",
            )
        except Exception as exc:
            self._update_performance_status(job_id, "failed")
            self.store.update_job(
                job_id,
                status="failed",
                phase="failed",
                pid=None,
                error=str(exc),
            )
            self.manager.cleanup()

    def _handle_approval(self, job: dict[str, Any]) -> None:
        action = str(job.get("requested_action") or "")
        if action == "reject":
            self.store.update_job(
                job["id"], status="rejected", phase="rejected", requested_action=""
            )
            self.manager.cleanup()
        elif action == "publish":
            try:
                publish_view = str(job.get("publish_view") or "baseline")
                self.store.update_job(
                    job["id"], status="publishing", phase="publishing", requested_action=""
                )
                current = self.store.get_job(job["id"]) or job
                report = self._validate_job_result(current, view=publish_view)
                current = self.store.update_job(job["id"], report_json=report)
                release_id = self.manager.publish(current, view=publish_view)
                self.store.update_job(
                    job["id"],
                    status="published",
                    phase="published",
                    release_id=release_id,
                    published_at=utc_now(),
                )
                self.manager.cleanup()
            except Exception as exc:
                self._update_performance_status(job["id"], "failed")
                self.store.update_job(
                    job["id"], status="failed", phase="failed", error=str(exc)
                )
                self.manager.cleanup()

    def _recover_publishing(self, job: dict[str, Any]) -> None:
        try:
            publish_view = str(job.get("publish_view") or "baseline")
            current_release_id = self.manager.current_release_id()
            if current_release_id != str(job.get("release_id") or ""):
                report = self._validate_job_result(job, view=publish_view)
                job = self.store.update_job(job["id"], report_json=report)
                release_id = self.manager.publish(job, view=publish_view)
            else:
                release_id = current_release_id
            self.store.update_job(
                job["id"],
                status="published",
                phase="published",
                release_id=release_id,
                requested_action="",
                published_at=utc_now(),
            )
            self.manager.cleanup()
        except Exception as exc:
            self._update_performance_status(job["id"], "failed")
            self.store.update_job(
                job["id"],
                status="failed",
                phase="failed",
                error=str(exc),
                requested_action="",
            )
            self.manager.cleanup()

    def recover(self) -> None:
        self.manager.bootstrap()
        self.manager.recover_publish()
        for job in self.store.list_jobs_by_status(
            {"validating", "staging", "running", "validating_result", "publishing", "cancelling"}
        ):
            if job["status"] == "publishing":
                self._recover_publishing(job)
                continue
            if job["status"] == "cancelling":
                if process_alive(job.get("pid")):
                    terminate_process_group(int(job["pid"]))
                self.store.update_job(job["id"], status="cancelled", phase="cancelled", pid=None)
                self._update_performance_status(job["id"], "cancelled")
                self.manager.cleanup()
                continue
            restart_pipeline = job["status"] in {"validating", "staging"}
            self._run_job(job, resume=not restart_pipeline)

    def run_forever(self, once: bool = False) -> None:
        self.acquire_worker_lock()
        try:
            self.recover()
            while True:
                awaiting = self.store.list_jobs_by_status({"awaiting_approval"})
                if awaiting:
                    self._handle_approval(awaiting[0])
                else:
                    job = self.store.claim_next_job()
                    if job:
                        self._run_job(job)
                    elif once:
                        return
                if once:
                    return
                time.sleep(self.poll_seconds)
        finally:
            self.release_worker_lock()
