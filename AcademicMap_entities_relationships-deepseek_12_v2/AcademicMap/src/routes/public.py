from __future__ import annotations

from flask import Flask, jsonify, render_template

from src.services.bundle_service import load_bundle


def _quality_status(bundle: dict) -> dict:
    meta = bundle.get("meta") or {}
    gates = bundle.get("quality_gates") or meta.get("semantic_quality_gates") or {}
    passed = bool(gates.get("passed")) if isinstance(gates, dict) and "passed" in gates else None
    blocked_reasons = list(gates.get("blocked_reasons") or gates.get("failures") or []) if isinstance(gates, dict) else []
    preview_kind = str(meta.get("preview_kind") or "")
    view = "candidate" if "constrained" in preview_kind or meta.get("candidate_v2") else "baseline"
    quality = bundle.get("quality_report") or {}
    return {
        "view": view,
        "candidate_quality_passed": passed,
        "review_queue_count": int(quality.get("review_queue_size") or 0),
        "quarantined_relationship_count": int(
            quality.get("quarantined_relationship_count")
            or quality.get("rejected_relationship_count")
            or 0
        ),
        "blocked_reasons": blocked_reasons,
    }


def register_public_routes(app: Flask, manager) -> None:
    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/results")
    def get_results():
        try:
            return jsonify(load_bundle(manager.active_bundle_path()))
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 500

    @app.get("/api/status")
    def get_status():
        try:
            return jsonify(_quality_status(load_bundle(manager.active_bundle_path())))
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 500
