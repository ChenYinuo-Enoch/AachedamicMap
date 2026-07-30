from __future__ import annotations

import json
import secrets
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request

from src.incremental_jobs import atomic_write_json, load_json, validate_upload_directory
from src.services.bundle_service import load_bundle
from src.services.job_service import public_job, save_upload_files


def _admin_error(configured_token: str):
    if not configured_token:
        return jsonify({"error": "Incremental administration is not configured"}), 503
    authorization = request.headers.get("Authorization", "")
    bearer = authorization[7:].strip() if authorization.lower().startswith("bearer ") else ""
    legacy = request.headers.get("X-Admin-Token", "")
    provided = bearer or legacy
    if not provided or not secrets.compare_digest(provided, configured_token):
        return jsonify({"error": "Invalid administrator token"}), 401
    return None


def _candidate_publish_blockers(manager, job_id: str) -> list[str]:
    report_path = (
        manager.job_release_path(job_id)
        / "AcademicMap"
        / "outputs"
        / "constraints"
        / "constraint_report.json"
    )
    report = load_json(report_path, {}) or {}
    gates = report.get("quality_gates") or {}
    if not report:
        return ["missing_constraint_report"]
    if gates.get("passed") is not True:
        failures = gates.get("failures") or gates.get("blocked_reasons") or []
        return [str(value) for value in failures] or ["semantic_quality_gates_failed"]
    return []


def register_admin_routes(
    app: Flask,
    manager,
    *,
    configured_admin_token: str,
    max_upload_mb: int,
    max_upload_files: int,
) -> None:
    store = manager.store

    @app.errorhandler(413)
    def upload_too_large(_error):
        return jsonify({"error": f"Upload exceeds the {max_upload_mb} MB limit"}), 413

    @app.post("/api/incremental/jobs")
    def create_incremental_job():
        auth_error = _admin_error(configured_admin_token)
        if auth_error:
            return auth_error
        job_id = uuid.uuid4().hex
        try:
            default_year = int(request.form.get("default_year") or datetime.now().year)
            if default_year < 1900 or default_year > 2100:
                raise ValueError("default_year must be between 1900 and 2100")
            files, upload_dir = save_upload_files(request, manager, job_id, max_upload_files)
            active_structured = manager.current_release_path() / "AcademicMap" / "data" / "processed" / "structured_output.json"
            validation, accepted = validate_upload_directory(upload_dir, default_year, active_structured)
            input_dir = manager.job_input_path(job_id)
            input_dir.mkdir(parents=True, exist_ok=False)
            normalized = [
                {
                    "id": paper.get("paper_id", ""),
                    "year": paper.get("year", default_year),
                    "title": paper.get("title", ""),
                    "abstract": paper.get("abstract", ""),
                    "url": paper.get("url", ""),
                }
                for paper in accepted
            ]
            atomic_write_json(input_dir / "accepted_papers.json", normalized)
            job = store.create_job(
                job_id=job_id,
                default_year=default_year,
                base_release_id=manager.current_release_id(),
                files=files,
                validation=validation,
            )
            return jsonify(public_job(manager, job)), 201
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            shutil.rmtree(manager.job_path(job_id), ignore_errors=True)
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(manager.job_path(job_id), ignore_errors=True)
            return jsonify({"error": str(exc)}), 500

    @app.get("/api/incremental/jobs")
    def list_incremental_jobs():
        auth_error = _admin_error(configured_admin_token)
        if auth_error:
            return auth_error
        return jsonify({"jobs": [public_job(manager, job) for job in store.list_jobs(limit=10)]})

    @app.get("/api/incremental/jobs/<job_id>")
    def get_incremental_job(job_id: str):
        auth_error = _admin_error(configured_admin_token)
        if auth_error:
            return auth_error
        job = store.get_job(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        return jsonify(public_job(manager, job, include_log=True))

    @app.get("/api/incremental/jobs/<job_id>/preview")
    def preview_incremental_job(job_id: str):
        auth_error = _admin_error(configured_admin_token)
        if auth_error:
            return auth_error
        job = store.get_job(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        if job["status"] not in {"awaiting_approval", "publishing", "published"}:
            return jsonify({"error": "Preview is not available for this job"}), 409
        view = str(request.args.get("view") or "baseline").strip().lower()
        if view not in {"baseline", "constrained"}:
            return jsonify({"error": "view must be baseline or constrained"}), 400
        try:
            path = manager.preview_bundle_path(job_id, view=view)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if not path.is_file():
            return jsonify({"error": f"{view} preview bundle is missing"}), 404
        return jsonify(load_bundle(path))

    def request_job_action(job_id: str, action: str, *, publish_view: str = "baseline"):
        auth_error = _admin_error(configured_admin_token)
        if auth_error:
            return auth_error
        if action == "publish" and publish_view == "constrained":
            blockers = _candidate_publish_blockers(manager, job_id)
            if blockers:
                return jsonify({
                    "error": "Candidate publication blocked by semantic quality gates",
                    "blocked_reasons": blockers,
                }), 409
        try:
            job = store.request_action(job_id, action, publish_view=publish_view)
            return jsonify(public_job(manager, job))
        except KeyError:
            return jsonify({"error": "Job not found"}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 409

    @app.post("/api/incremental/jobs/<job_id>/publish")
    def publish_incremental_job(job_id: str):
        payload = request.get_json(silent=True) or {}
        publish_view = str(payload.get("view") or request.args.get("view") or "baseline").strip().lower()
        if publish_view not in {"baseline", "constrained"}:
            return jsonify({"error": "view must be baseline or constrained"}), 400
        return request_job_action(job_id, "publish", publish_view=publish_view)

    @app.post("/api/incremental/jobs/<job_id>/reject")
    def reject_incremental_job(job_id: str):
        return request_job_action(job_id, "reject")

    @app.post("/api/incremental/jobs/<job_id>/cancel")
    def cancel_incremental_job(job_id: str):
        return request_job_action(job_id, "cancel")

    @app.post("/api/incremental/jobs/<job_id>/retry")
    def retry_incremental_job(job_id: str):
        auth_error = _admin_error(configured_admin_token)
        if auth_error:
            return auth_error
        source_job = store.get_job(job_id)
        if not source_job:
            return jsonify({"error": "Job not found"}), 404
        if source_job["status"] not in {"failed", "cancelled", "rejected"}:
            return jsonify({"error": "Only failed, cancelled, or rejected jobs can be retried"}), 409
        new_job_id = uuid.uuid4().hex
        try:
            source_upload = manager.job_upload_path(job_id)
            upload_dir = manager.job_upload_path(new_job_id)
            shutil.copytree(source_upload, upload_dir)
            default_year = int(source_job["default_year"])
            active_structured = manager.current_release_path() / "AcademicMap" / "data" / "processed" / "structured_output.json"
            validation, accepted = validate_upload_directory(upload_dir, default_year, active_structured)
            input_dir = manager.job_input_path(new_job_id)
            input_dir.mkdir(parents=True, exist_ok=False)
            atomic_write_json(
                input_dir / "accepted_papers.json",
                [
                    {
                        "id": paper.get("paper_id", ""),
                        "year": paper.get("year", default_year),
                        "title": paper.get("title", ""),
                        "abstract": paper.get("abstract", ""),
                        "url": paper.get("url", ""),
                    }
                    for paper in accepted
                ],
            )
            files = [
                {"name": path.name, "original_name": path.name, "size": path.stat().st_size}
                for path in sorted(upload_dir.iterdir()) if path.is_file()
            ]
            job = store.create_job(
                job_id=new_job_id,
                default_year=default_year,
                base_release_id=manager.current_release_id(),
                files=files,
                validation=validation,
                retry_of=job_id,
            )
            return jsonify(public_job(manager, job)), 201
        except ValueError as exc:
            shutil.rmtree(manager.job_path(new_job_id), ignore_errors=True)
            return jsonify({"error": str(exc)}), 409
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(manager.job_path(new_job_id), ignore_errors=True)
            return jsonify({"error": str(exc)}), 500
