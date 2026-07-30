from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1] / "AcademicMap"
sys.path.insert(0, str(PROJECT_DIR))

from src.web_app import create_app
from src.incremental_jobs import ReleaseManager

from test_incremental_jobs import make_project


class WebJobTests(unittest.TestCase):
    def test_auth_upload_and_public_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            app = create_app(
                str(project / "AcademicMap/outputs/unified_academic_map_bundle.json"),
                project_root=project,
                runtime_root=root / "runtime",
                admin_token="test-token",
            )
            app.testing = True
            client = app.test_client()

            self.assertEqual(client.get("/api/results").status_code, 200)
            self.assertEqual(client.get("/api/incremental/jobs").status_code, 401)

            upload_payload = json.dumps(
                [{"id": "new_001", "year": 2026, "title": "New Paper", "abstract": "A new abstract."}]
            ).encode("utf-8")
            response = client.post(
                "/api/incremental/jobs",
                data={
                    "default_year": "2026",
                    "files": (io.BytesIO(upload_payload), "new.json"),
                },
                headers={"X-Admin-Token": "test-token"},
                content_type="multipart/form-data",
            )
            self.assertEqual(response.status_code, 201, response.get_json())
            job = response.get_json()
            self.assertEqual(job["status"], "queued")
            self.assertEqual(job["validation"]["new_paper_count"], 1)

            metrics_path = root / "runtime" / "jobs" / job["id"] / "pipeline_metrics.json"
            metrics_path.write_text(
                json.dumps(
                    {
                        "status": "running",
                        "elapsed_seconds": 12.5,
                        "totals": {"http_attempts": 3, "total_tokens": 120},
                        "stages": [],
                    }
                ),
                encoding="utf-8",
            )
            detail = client.get(
                f"/api/incremental/jobs/{job['id']}",
                headers={"X-Admin-Token": "test-token"},
            )
            self.assertEqual(detail.status_code, 200)
            self.assertEqual(detail.get_json()["performance"]["totals"]["total_tokens"], 120)

            listing = client.get(
                "/api/incremental/jobs", headers={"X-Admin-Token": "test-token"}
            )
            self.assertEqual(listing.status_code, 200)
            self.assertEqual(len(listing.get_json()["jobs"]), 1)

    def test_rejects_unsupported_upload(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            app = create_app(
                str(project / "AcademicMap/outputs/unified_academic_map_bundle.json"),
                project_root=project,
                runtime_root=root / "runtime",
                admin_token="test-token",
            )
            app.testing = True
            response = app.test_client().post(
                "/api/incremental/jobs",
                data={"files": (io.BytesIO(b"bad"), "papers.zip")},
                headers={"X-Admin-Token": "test-token"},
                content_type="multipart/form-data",
            )
            self.assertEqual(response.status_code, 400)

    def test_rejects_invalid_utf8_and_missing_required_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            app = create_app(
                str(project / "AcademicMap/outputs/unified_academic_map_bundle.json"),
                project_root=project,
                runtime_root=root / "runtime",
                admin_token="test-token",
            )
            app.testing = True
            client = app.test_client()
            headers = {"X-Admin-Token": "test-token"}
            bad_encoding = client.post(
                "/api/incremental/jobs",
                data={"files": (io.BytesIO(b"\xff\xfe\x00"), "papers.txt")},
                headers=headers,
                content_type="multipart/form-data",
            )
            self.assertEqual(bad_encoding.status_code, 400)

            missing_abstract = json.dumps([{"id": "new_001", "title": "No Abstract"}]).encode()
            bad_schema = client.post(
                "/api/incremental/jobs",
                data={"files": (io.BytesIO(missing_abstract), "papers.json")},
                headers=headers,
                content_type="multipart/form-data",
            )
            self.assertEqual(bad_schema.status_code, 400)
            self.assertIn("abstract", bad_schema.get_json()["error"])

    def test_preview_switches_between_baseline_and_constrained_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            runtime = root / "runtime"
            manager = ReleaseManager(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            base_release_id = manager.bootstrap()["release_id"]
            job = manager.store.create_job(
                job_id="preview-job",
                default_year=2026,
                base_release_id=base_release_id,
                files=[],
                validation={"new_paper_count": 1},
            )
            release = manager.stage_job(job["id"], base_release_id)
            baseline_path = (
                release / "AcademicMap/outputs/unified_academic_map_bundle.json"
            )
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            baseline["meta"] = {"preview_kind": "published-enforce"}
            baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
            preserved_baseline = {
                **baseline,
                "meta": {"preview_kind": "baseline"},
            }
            constrained = {**baseline, "meta": {"preview_kind": "constrained"}}
            constraint_outputs = (
                release
                / "AcademicMap/outputs/constraints"
            )
            constraint_outputs.mkdir(parents=True, exist_ok=True)
            (constraint_outputs / "baseline_unified_bundle.json").write_text(
                json.dumps(preserved_baseline), encoding="utf-8"
            )
            constrained_path = constraint_outputs / "candidate_unified_bundle.json"
            constrained_path.write_text(json.dumps(constrained), encoding="utf-8")
            (constraint_outputs / "constraint_report.json").write_text(
                json.dumps({"quality_gates": {"passed": True}}), encoding="utf-8"
            )
            manager.store.update_job(
                job["id"],
                status="awaiting_approval",
                phase="awaiting_approval",
            )

            app = create_app(
                str(project / "AcademicMap/outputs/unified_academic_map_bundle.json"),
                project_root=project,
                runtime_root=runtime,
                admin_token="test-token",
            )
            app.testing = True
            client = app.test_client()
            endpoint = f"/api/incremental/jobs/{job['id']}/preview"

            self.assertEqual(client.get(endpoint).status_code, 401)
            baseline_response = client.get(
                f"{endpoint}?view=baseline",
                headers={"X-Admin-Token": "test-token"},
            )
            constrained_response = client.get(
                f"{endpoint}?view=constrained",
                headers={"X-Admin-Token": "test-token"},
            )
            invalid_response = client.get(
                f"{endpoint}?view=unknown",
                headers={"X-Admin-Token": "test-token"},
            )

            self.assertEqual(baseline_response.status_code, 200)
            self.assertEqual(constrained_response.status_code, 200)
            self.assertEqual(invalid_response.status_code, 400)
            self.assertEqual(
                baseline_response.get_json()["meta"]["preview_kind"], "baseline"
            )
            self.assertEqual(
                constrained_response.get_json()["meta"]["preview_kind"],
                "constrained",
            )
            publish_endpoint = f"/api/incremental/jobs/{job['id']}/publish"
            invalid_publish = client.post(
                publish_endpoint,
                json={"view": "unknown"},
                headers={"X-Admin-Token": "test-token"},
            )
            self.assertEqual(invalid_publish.status_code, 400)
            publish = client.post(
                publish_endpoint,
                json={"view": "constrained"},
                headers={"X-Admin-Token": "test-token"},
            )
            self.assertEqual(publish.status_code, 200)
            self.assertEqual(publish.get_json()["publish_view"], "constrained")
            stored = manager.store.get_job(job["id"])
            self.assertEqual(stored["requested_action"], "publish")


if __name__ == "__main__":
    unittest.main()
