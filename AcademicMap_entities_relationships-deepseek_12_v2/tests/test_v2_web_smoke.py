from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AcademicMap"))

from src.web_app import create_app


def _project(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "project"
    academic = project / "AcademicMap"
    (academic / "data" / "processed").mkdir(parents=True)
    (academic / "outputs").mkdir(parents=True)
    (project / "runs" / "by_top_theme").mkdir(parents=True)
    (academic / "data" / "processed" / "structured_output.json").write_text("[]", encoding="utf-8")
    bundle = {
        "meta": {"candidate_v2": True},
        "papers": [], "entities": [], "relationships": [],
        "graph": {"nodes": [], "edges": []},
        "quality_gates": {"passed": True},
    }
    bundle_path = academic / "outputs" / "academic_map_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    return project, bundle_path


def test_web_smoke_and_bearer_admin_auth(tmp_path: Path) -> None:
    project, bundle = _project(tmp_path)
    app = create_app(str(bundle), project_root=project, runtime_root=tmp_path / "runtime", admin_token="token-v2")
    client = app.test_client()
    page = client.get("/")
    assert page.status_code == 200
    assert b"AcademicMap Viewer" in page.data
    assert client.get("/api/results").status_code == 200
    assert client.get("/api/status").get_json()["candidate_quality_passed"] is True
    assert client.get("/api/incremental/jobs").status_code == 401
    authorized = client.get("/api/incremental/jobs", headers={"Authorization": "Bearer token-v2"})
    assert authorized.status_code == 200
