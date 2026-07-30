from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parents[1] / "AcademicMap"
sys.path.insert(0, str(PROJECT_DIR))

from src.incremental_jobs import (
    JobStore,
    IncrementalWorker,
    ReleaseManager,
    phase_from_log,
    pipeline_command,
    validate_candidate_release,
    validate_upload_directory,
)
from src.extractor import REQUIRED_EXTRACTION_FIELDS, extract_structured_records
import src.extractor as academic_extractor


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def make_project(root: Path) -> Path:
    project = root / "project"
    structured = [
        {
            "paper_id": "base_001",
            "year": 2026,
            "title": "Existing Paper",
            "abstract": "Existing abstract.",
        }
    ]
    bundle = {
        "papers": structured,
        "records": structured,
        "entities": [],
        "relationships": [],
        "entity_graph": {"nodes": [], "edges": []},
        "taxonomy_tree": {"children": []},
        "quality_report": {},
    }
    write_json(project / "AcademicMap/data/processed/structured_output.json", structured)
    write_json(project / "AcademicMap/outputs/unified_academic_map_bundle.json", bundle)
    write_json(project / "AcademicMap/outputs/academic_map_bundle.json", bundle)
    write_json(project / "AcademicMap/outputs/paper_taxonomy_tree.json", {"children": []})
    write_json(project / "AcademicMap/outputs/knowledge_graph.json", {"nodes": [], "edges": []})
    (project / "AcademicMap/outputs/research_database.csv").write_text("paper_id\nbase_001\n", encoding="utf-8")
    (project / "AcademicMap/outputs/trend_plot.png").write_bytes(b"png")
    (project / "runs/by_top_theme").mkdir(parents=True)
    return project


class IncrementalJobTests(unittest.TestCase):
    def test_phase_from_log_uses_the_latest_pipeline_marker(self):
        text = "\n".join(
            [
                "Step 2 started",
                "[constraint] start mode=shadow",
            ]
        )
        self.assertEqual(phase_from_log(text), "constraint_analysis")
        self.assertEqual(
            phase_from_log(f"{text}\n[unified] wrote candidate.json"),
            "building_bundle",
        )

    def test_taxonomy_openai_failure_is_counted(self):
        before = academic_extractor.metrics_snapshot()
        with patch.object(
            academic_extractor,
            "_query_openai_json",
            side_effect=RuntimeError("service unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "service unavailable"):
                academic_extractor.query_json("prompt", "openai", object(), "system")
        delta = academic_extractor.metrics_delta(academic_extractor.metrics_snapshot(), before)
        self.assertEqual(delta["failures"], 1)

    def test_academic_extraction_reports_each_completed_paper(self):
        papers = [
            {"paper_id": "one", "year": 2026, "title": "One", "abstract": "A"},
            {"paper_id": "two", "year": 2026, "title": "Two", "abstract": "B"},
        ]
        existing = {
            paper["paper_id"]: {
                **paper,
                **{key: ([] if key in {"techniques", "dataset"} else "value") for key in REQUIRED_EXTRACTION_FIELDS},
            }
            for paper in papers
        }
        completed = []
        records = extract_structured_records(
            papers,
            provider="openai",
            config=None,
            existing=existing,
            progress_callback=lambda current, total: completed.append((current, total)),
        )
        self.assertEqual(len(records), 2)
        self.assertEqual(completed, [(1, 2), (2, 2)])

    def test_pipeline_command_includes_performance_controls(self):
        root = Path("/project")
        command = pipeline_command(
            root,
            Path("/release"),
            Path("/uploads"),
            2026,
            metrics_path=Path("/runtime/jobs/one/pipeline_metrics.json"),
            cache_path=Path("/runtime/synonym_decisions.sqlite3"),
            paper_workers=4,
            pair_concurrency_min=4,
            pair_concurrency_max=8,
            cache_mode="use",
            pipeline_profile="full",
            constraint_mode="shadow",
            schema_discovery_mode="local",
        )
        joined = " ".join(command)
        self.assertIn("--paper-workers 4", joined)
        self.assertIn("--pair-concurrency-min 4", joined)
        self.assertIn("--pair-concurrency-max 8", joined)
        self.assertIn("--synonym-cache-mode use", joined)
        self.assertIn("pipeline_metrics.json", joined)
        self.assertIn("synonym_decisions.sqlite3", joined)
        self.assertIn("--pipeline-profile full", joined)
        self.assertIn("--constraint-mode shadow", joined)
        self.assertIn("--schema-discovery-mode local", joined)

    def test_terminal_metric_status_closes_running_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            runtime = root / "runtime"
            worker = IncrementalWorker(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            write_json(
                worker.manager.job_metrics_path("job-one"),
                {
                    "status": "running",
                    "stages": [{"name": "theme_synonyms", "status": "running"}],
                },
            )
            worker._update_performance_status("job-one", "cancelled")
            performance = json.loads(
                worker.manager.job_metrics_path("job-one").read_text(encoding="utf-8")
            )
            self.assertEqual(performance["status"], "cancelled")
            self.assertEqual(performance["stages"][0]["status"], "cancelled")
            self.assertTrue(performance["stages"][0]["finished_at"])

    def test_bootstrap_and_queue_blocking(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            runtime = root / "runtime"
            manager = ReleaseManager(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            pointer = manager.bootstrap()
            self.assertTrue(manager.active_bundle_path().is_file())
            self.assertTrue(pointer["release_id"].startswith("bootstrap-"))

            store = JobStore(runtime)
            first = store.create_job(
                job_id="first",
                default_year=2026,
                base_release_id=pointer["release_id"],
                files=[],
                validation={"new_paper_count": 1},
            )
            store.create_job(
                job_id="second",
                default_year=2026,
                base_release_id=pointer["release_id"],
                files=[],
                validation={"new_paper_count": 1},
            )
            claimed = store.claim_next_job()
            self.assertEqual(claimed["id"], first["id"])
            store.update_job("first", status="awaiting_approval", phase="awaiting_approval")
            self.assertIsNone(store.claim_next_job())
            store.update_job("first", status="rejected", phase="rejected")
            self.assertEqual(store.claim_next_job()["id"], "second")

    def test_upload_validation_deduplicates_existing_and_uploaded_titles(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            upload = root / "uploads"
            upload.mkdir()
            write_json(
                upload / "papers.json",
                [
                    {"id": "base_001", "title": "Existing Paper", "abstract": "duplicate"},
                    {"id": "new_001", "title": "New Paper", "abstract": "new abstract", "year": 2026},
                    {"id": "new_002", "title": "New Paper", "abstract": "same title", "year": 2026},
                ],
            )
            report, accepted = validate_upload_directory(
                upload,
                2026,
                project / "AcademicMap/data/processed/structured_output.json",
            )
            self.assertEqual(report["new_paper_count"], 1)
            self.assertEqual(report["skipped_paper_count"], 2)
            self.assertEqual(accepted[0]["paper_id"], "new_001")

    def test_quality_gate_and_atomic_publish(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            manager = ReleaseManager(
                project,
                root / "runtime",
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            base_id = manager.bootstrap()["release_id"]
            job = manager.store.create_job(
                job_id="publish-me",
                default_year=2026,
                base_release_id=base_id,
                files=[],
                validation={"new_paper_count": 1},
            )
            release = manager.stage_job(job["id"], base_id)
            structured_path = release / "AcademicMap/data/processed/structured_output.json"
            bundle_path = release / "AcademicMap/outputs/unified_academic_map_bundle.json"
            structured = json.loads(structured_path.read_text(encoding="utf-8"))
            structured.append(
                {"paper_id": "new_001", "year": 2026, "title": "New Paper", "abstract": "New."}
            )
            write_json(structured_path, structured)
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
            bundle["papers"] = structured
            bundle["records"] = structured
            write_json(bundle_path, bundle)

            report = validate_candidate_release(
                release, manager.release_path(base_id), expected_new_count=1
            )
            self.assertEqual(report["delta"]["papers"], 1)
            job = manager.store.update_job(
                job["id"], release_id="release-publish-me", report_json=report
            )
            release_id = manager.publish(job)
            self.assertEqual(manager.current_release_id(), release_id)
            canonical = json.loads(
                (project / "AcademicMap/outputs/unified_academic_map_bundle.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(len(canonical["papers"]), 2)

            stale_release = manager.job_release_path("stale")
            shutil.copytree(manager.release_path(base_id), stale_release)
            with self.assertRaisesRegex(RuntimeError, "stale"):
                manager.publish(
                    {
                        "id": "stale",
                        "base_release_id": base_id,
                        "release_id": "release-stale",
                    }
                )

    def test_shadow_candidate_can_be_revalidated_and_published_without_pipeline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            runtime = root / "runtime"
            manager = ReleaseManager(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            base_id = manager.bootstrap()["release_id"]
            job = manager.store.create_job(
                job_id="publish-constrained",
                default_year=2026,
                base_release_id=base_id,
                files=[],
                validation={"new_paper_count": 1},
            )
            release = manager.stage_job(job["id"], base_id)
            structured_path = release / "AcademicMap/data/processed/structured_output.json"
            baseline_path = release / "AcademicMap/outputs/unified_academic_map_bundle.json"
            candidate_path = (
                release
                / "AcademicMap/outputs/constraints/candidate_unified_bundle.json"
            )
            structured = json.loads(structured_path.read_text(encoding="utf-8"))
            structured.append(
                {
                    "paper_id": "new_001",
                    "year": 2026,
                    "title": "New Paper",
                    "abstract": "New.",
                }
            )
            write_json(structured_path, structured)
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            baseline["papers"] = structured
            baseline["records"] = structured
            baseline["meta"] = {"view": "baseline"}
            write_json(baseline_path, baseline)
            candidate = dict(baseline)
            candidate["meta"] = {"view": "constrained"}
            write_json(candidate_path, candidate)
            manager.store.update_job(
                job["id"],
                status="awaiting_approval",
                phase="awaiting_approval",
                release_id="release-publish-constrained",
            )
            manager.store.request_action(
                job["id"],
                "publish",
                publish_view="constrained",
            )
            worker = IncrementalWorker(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
                poll_seconds=0.01,
            )
            with patch("src.incremental_jobs.subprocess.Popen") as process:
                worker._handle_approval(manager.store.get_job(job["id"]) or {})
            process.assert_not_called()
            published = manager.store.get_job(job["id"])
            self.assertEqual(published["status"], "published")
            self.assertEqual(published["publish_view"], "constrained")
            active = json.loads(manager.active_bundle_path().read_text(encoding="utf-8"))
            self.assertEqual(active["meta"]["view"], "constrained")
            self.assertEqual(published["report"]["validated_view"], "constrained")

    def test_quality_gate_rejects_invalid_graph_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            manager = ReleaseManager(
                project,
                root / "runtime",
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            base_id = manager.bootstrap()["release_id"]
            release = manager.job_release_path("invalid")
            shutil.copytree(manager.release_path(base_id), release)
            structured_path = release / "AcademicMap/data/processed/structured_output.json"
            bundle_path = release / "AcademicMap/outputs/unified_academic_map_bundle.json"
            structured = json.loads(structured_path.read_text(encoding="utf-8"))
            structured.append(
                {"paper_id": "new_001", "year": 2026, "title": "New Paper", "abstract": "New."}
            )
            write_json(structured_path, structured)
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
            bundle["papers"] = structured
            bundle["records"] = structured
            bundle["entity_graph"] = {
                "nodes": [{"id": "known"}],
                "edges": [{"from": "known", "to": "missing"}],
            }
            write_json(bundle_path, bundle)
            with self.assertRaisesRegex(ValueError, "missing node"):
                validate_candidate_release(
                    release, manager.release_path(base_id), expected_new_count=1
                )

    def test_worker_collects_short_lived_process_and_marks_bad_result_failed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            runtime = root / "runtime"
            manager = ReleaseManager(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            base_id = manager.bootstrap()["release_id"]
            manager.store.create_job(
                job_id="worker-job",
                default_year=2026,
                base_release_id=base_id,
                files=[],
                validation={"new_paper_count": 1},
            )
            manager.job_input_path("worker-job").mkdir(parents=True)
            write_json(
                manager.job_metrics_path("worker-job"),
                {"status": "running", "elapsed_seconds": 0, "totals": {}, "stages": []},
            )
            worker = IncrementalWorker(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
                poll_seconds=0.01,
            )
            with patch(
                "src.incremental_jobs.pipeline_command",
                return_value=[sys.executable, "-c", "print('fake pipeline finished')"],
            ):
                worker.run_forever(once=True)
            job = manager.store.get_job("worker-job")
            self.assertEqual(job["status"], "failed")
            self.assertIsNotNone(job["exit_code"])
            self.assertIn("paper count mismatch", job["error"].lower())
            performance = json.loads(
                manager.job_metrics_path("worker-job").read_text(encoding="utf-8")
            )
            self.assertEqual(performance["status"], "failed")

    def test_recovery_restarts_a_job_interrupted_during_staging(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            runtime = root / "runtime"
            manager = ReleaseManager(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            base_id = manager.bootstrap()["release_id"]
            manager.store.create_job(
                job_id="staging-job",
                default_year=2026,
                base_release_id=base_id,
                files=[],
                validation={"new_paper_count": 1},
            )
            manager.store.update_job("staging-job", status="staging", phase="staging")
            manager.job_input_path("staging-job").mkdir(parents=True)
            worker = IncrementalWorker(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
                poll_seconds=0.01,
            )
            with patch(
                "src.incremental_jobs.pipeline_command",
                return_value=[sys.executable, "-c", "print('restarted')"],
            ) as command:
                worker.recover()
            command.assert_called_once()
            self.assertEqual(manager.store.get_job("staging-job")["status"], "failed")

    def test_cancel_arriving_during_staging_prevents_pipeline_spawn(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            runtime = root / "runtime"
            manager = ReleaseManager(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            base_id = manager.bootstrap()["release_id"]
            manager.store.create_job(
                job_id="cancel-during-stage",
                default_year=2026,
                base_release_id=base_id,
                files=[],
                validation={"new_paper_count": 1},
            )
            manager.job_input_path("cancel-during-stage").mkdir(parents=True)
            worker = IncrementalWorker(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
                poll_seconds=0.01,
            )
            original_stage = worker.manager.stage_job

            def stage_then_cancel(job_id, release_id):
                release = original_stage(job_id, release_id)
                worker.store.request_action(job_id, "cancel")
                return release

            with patch.object(worker.manager, "stage_job", side_effect=stage_then_cancel), patch(
                "src.incremental_jobs.pipeline_command"
            ) as command:
                worker.run_forever(once=True)
            command.assert_not_called()
            self.assertEqual(
                manager.store.get_job("cancel-during-stage")["status"], "cancelled"
            )

    def test_publish_request_revalidates_candidate_before_switching(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            runtime = root / "runtime"
            manager = ReleaseManager(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            base_id = manager.bootstrap()["release_id"]
            job = manager.store.create_job(
                job_id="invalid-preview",
                default_year=2026,
                base_release_id=base_id,
                files=[],
                validation={"new_paper_count": 1},
            )
            manager.stage_job(job["id"], base_id)
            manager.store.update_job(
                job["id"],
                status="awaiting_approval",
                phase="awaiting_approval",
                release_id="release-invalid-preview",
            )
            manager.store.request_action(job["id"], "publish")
            write_json(
                manager.job_metrics_path(job["id"]),
                {"status": "completed", "elapsed_seconds": 1, "totals": {}, "stages": []},
            )
            worker = IncrementalWorker(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
                poll_seconds=0.01,
            )
            worker.run_forever(once=True)
            result = manager.store.get_job(job["id"])
            self.assertEqual(result["status"], "failed")
            self.assertEqual(manager.current_release_id(), base_id)
            performance = json.loads(
                manager.job_metrics_path(job["id"]).read_text(encoding="utf-8")
            )
            self.assertEqual(performance["status"], "failed")
            self.assertEqual(performance["stages"][-1]["status"], "failed")

    def test_recovery_completes_job_when_pointer_already_switched(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = make_project(root)
            runtime = root / "runtime"
            manager = ReleaseManager(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
            )
            base_id = manager.bootstrap()["release_id"]
            job = manager.store.create_job(
                job_id="publishing-recovery",
                default_year=2026,
                base_release_id=base_id,
                files=[],
                validation={"new_paper_count": 1},
            )
            release = manager.stage_job(job["id"], base_id)
            structured_path = release / "AcademicMap/data/processed/structured_output.json"
            bundle_path = release / "AcademicMap/outputs/unified_academic_map_bundle.json"
            structured = json.loads(structured_path.read_text(encoding="utf-8"))
            structured.append(
                {"paper_id": "new_001", "year": 2026, "title": "New Paper", "abstract": "New."}
            )
            write_json(structured_path, structured)
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
            bundle["papers"] = structured
            bundle["records"] = structured
            write_json(bundle_path, bundle)
            report = validate_candidate_release(
                release, manager.release_path(base_id), expected_new_count=1
            )
            job = manager.store.update_job(
                job["id"],
                status="publishing",
                phase="publishing",
                release_id="release-publishing-recovery",
                report_json=report,
            )
            manager.publish(job)

            worker = IncrementalWorker(
                project,
                runtime,
                project / "AcademicMap/outputs/unified_academic_map_bundle.json",
                poll_seconds=0.01,
            )
            worker.recover()
            self.assertEqual(manager.store.get_job(job["id"])["status"], "published")


if __name__ == "__main__":
    unittest.main()
