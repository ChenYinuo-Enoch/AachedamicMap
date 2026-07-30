from __future__ import annotations

import contextlib
import io
import json
import pickle
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(METHODS))

if "openai" not in sys.modules:
    sys.modules["openai"] = SimpleNamespace(OpenAI=object)

import academicmap_pipeline.cli as pipeline_cli
import single
from academicmap_pipeline.metrics import PipelineMetrics, capture_timing_record
from academicmap_pipeline.theme_stage import _paper_extraction_worker
from methods_relationship_code_2.extraction import runner as extraction_runner
from methods_relationship_code_2.synonyms import pipeline as synonym_pipeline


def timing_record(
    stage: str,
    seconds: float,
    *,
    record_kind: str = "stage",
    metadata: dict | None = None,
    success: bool = True,
) -> dict:
    return {
        "stage": stage,
        "display_name": stage,
        "record_kind": record_kind,
        "elapsed_seconds": seconds,
        "success": success,
        "error": None if success else "ValueError: failed",
        "metadata": metadata or {},
    }


class TimingPipelineTests(unittest.TestCase):
    @staticmethod
    def _worker_task() -> dict:
        return {
            "theme": "theme-a",
            "papers_file": "papers.txt",
            "output_root": "methods_run",
            "run_index": 1,
            "paper": {
                "title": "Fake paper",
                "academic_paper_id": "paper-1",
            },
            "mode": "full",
            "llm_settings": {
                "model": "fake-model",
                "embedding_model": "fake-embedding",
                "api_key": "fake-key",
                "base_url": "http://example.invalid/v1",
                "embedding_api_key": "fake-key",
                "embedding_base_url": "http://example.invalid/v1",
                "timeout": 1,
                "pair_concurrency_min": 4,
                "pair_concurrency_max": 8,
            },
        }

    def test_timed_stage_records_failure_and_preserves_original_exception(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()) as output:
            path = Path(temp) / "metrics.json"
            tracker = PipelineMetrics(path, mode="full", config={"model": "fake"})
            with tracker.timed_stage(
                "academic_map",
                metadata={"mode": "full"},
            ):
                time.sleep(0.01)

            with self.assertRaisesRegex(ValueError, "original failure"):
                with tracker.timed_stage(
                    "bundle_assembly",
                    metadata={"mode": "full"},
                ):
                    raise ValueError("original failure")

            tracker.finish("failed", "ValueError: original failure")
            payload = json.loads(path.read_text(encoding="utf-8"))
            records = payload["timing"]["records"]
            self.assertEqual([record["stage"] for record in records], ["academic_map", "bundle_assembly"])
            self.assertTrue(records[0]["success"])
            self.assertGreaterEqual(records[0]["elapsed_seconds"], 0.005)
            self.assertFalse(records[1]["success"])
            self.assertEqual(records[1]["error"], "ValueError: original failure")
            self.assertIn("[TIMER START]", output.getvalue())
            self.assertIn("[TIMER END]", output.getvalue())
            self.assertIn("AcademicMap classification", path.read_text(encoding="utf-8"))

    def test_timer_terminal_messages_are_flushed(self):
        with patch("academicmap_pipeline.metrics.print") as printer:
            with capture_timing_record("academic_map"):
                pass
        timer_calls = [call for call in printer.call_args_list if call.args and "[TIMER" in call.args[0]]
        self.assertEqual(len(timer_calls), 2)
        self.assertTrue(all(call.kwargs.get("flush") is True for call in timer_calls))

    def test_timing_sink_failure_never_masks_business_failure(self):
        def broken_sink(record):
            raise OSError("timing disk failure")

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "business failure"):
                with capture_timing_record("academic_map", sink=broken_sink):
                    raise ValueError("business failure")

    def test_timing_sink_failure_does_not_fail_successful_business_work(self):
        completed = []

        def broken_sink(record):
            raise OSError("timing disk failure")

        with contextlib.redirect_stdout(io.StringIO()) as output:
            with capture_timing_record("academic_map", sink=broken_sink):
                completed.append(True)
        self.assertEqual(completed, [True])
        self.assertIn("[TIMER WARNING]", output.getvalue())

    def test_paper_worker_returns_timing_and_preserves_pickled_failure_record(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with patch.object(single, "run_extraction") as extraction:
                result = _paper_extraction_worker(self._worker_task())
            extraction.assert_called_once()
            self.assertTrue(result["timing_record"]["success"])
            self.assertEqual(result["timing_record"]["record_kind"], "paper")
            self.assertEqual(result["timing_record"]["metadata"]["paper_id"], "paper-1")

            original = RuntimeError("worker failed")
            with patch.object(single, "run_extraction", side_effect=original):
                with self.assertRaisesRegex(RuntimeError, "worker failed") as raised:
                    _paper_extraction_worker(self._worker_task())
        self.assertIs(raised.exception, original)
        transported = pickle.loads(pickle.dumps(raised.exception))
        self.assertFalse(transported._academicmap_timing_record["success"])
        self.assertEqual(
            transported._academicmap_timing_record["error"],
            "RuntimeError: worker failed",
        )

    def test_parallel_summary_uses_wall_time_without_double_counting_paper_work(self):
        with tempfile.TemporaryDirectory() as temp:
            tracker = PipelineMetrics(
                Path(temp) / "metrics.json",
                mode="full",
                config={"model": "fake", "paper_workers": 4},
                started_counter=time.perf_counter() - 100.0,
            )
            records = [
                timing_record("academic_map", 20.0),
                timing_record("single_extraction", 10.0, record_kind="phase"),
                timing_record(
                    "single_extraction",
                    6.0,
                    record_kind="paper",
                    metadata={"theme": "theme-a", "title": "Paper A"},
                ),
                timing_record(
                    "single_extraction",
                    7.0,
                    record_kind="paper",
                    metadata={"theme": "theme-b", "title": "Paper B"},
                ),
                timing_record("theme_synonym", 8.0, record_kind="theme", metadata={"theme": "theme-a"}),
                timing_record("cross_theme_synonym", 15.0),
                timing_record("bundle_assembly", 2.0),
            ]
            for record in records:
                tracker.add_timing_record(record, flush=False)
            tracker.set_kv_cache_detail(
                "single_extraction",
                {"calls": 2, "total_seconds": 2.0, "min_seconds": 0.5, "max_seconds": 1.5},
                flush=False,
            )
            tracker.set_kv_cache_detail(
                "entities_synonym",
                {"calls": 2, "total_seconds": 3.0, "min_seconds": 1.0, "max_seconds": 2.0},
                flush=False,
            )
            tracker.flush()
            timing = tracker.snapshot()["timing"]

            paper = timing["stage_summary"]["single_extraction"]
            self.assertEqual(paper["wall_seconds"], 10.0)
            self.assertEqual(paper["paper_work_seconds"], 13.0)
            self.assertEqual(paper["count"], 2)
            self.assertEqual(paper["average_seconds"], 6.5)
            self.assertEqual(paper["effective_parallelism"], 1.3)
            self.assertAlmostEqual(paper["percentage_of_pipeline"], 10.0, delta=0.2)
            self.assertAlmostEqual(timing["untracked_seconds"], 45.0, delta=0.3)
            self.assertEqual(timing["kv_cache_detail"]["total_seconds"], 5.0)
            self.assertEqual(
                sum(stage["total_seconds"] for stage in timing["stage_summary"].values()),
                55.0,
            )
            self.assertEqual(timing["slowest_papers"][0]["metadata"]["title"], "Paper B")

    def test_kv_cache_timer_observes_each_existing_call_once_and_keeps_fallback(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

        for module in (extraction_runner, synonym_pipeline):
            module.reset_kv_cache_timing_stats()
            with contextlib.redirect_stdout(io.StringIO()):
                with patch.object(module.urllib.request, "urlopen", return_value=Response()) as request:
                    module.clear_model_cache()
                request.assert_called_once()
                with patch.object(
                    module.urllib.request,
                    "urlopen",
                    side_effect=OSError("offline"),
                ) as failed_request:
                    module.clear_model_cache()
                failed_request.assert_called_once()
            stats = module.get_kv_cache_timing_stats()
            self.assertEqual(stats["calls"], 2)
            self.assertEqual(stats["failures"], 1)
            self.assertGreaterEqual(stats["total_seconds"], 0.0)

    def test_incremental_early_return_still_records_only_academic_map(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            tracker = PipelineMetrics(root / "metrics.json", mode="incremental", config={"model": "fake"})
            with patch.object(
                pipeline_cli,
                "run_academic_incremental_build",
                return_value=([], [], set(), {}),
            ) as academic_build, patch.object(pipeline_cli, "run_themes_parallel") as themes:
                pipeline_cli.run_incremental_update(
                    incremental_raw_dir=root / "uploads",
                    structured_path=root / "structured.json",
                    academic_bundle_path=root / "academic.json",
                    llm_config_path=root / "llm.json",
                    taxonomy_path=root / "taxonomy.json",
                    graph_path=root / "graph.json",
                    csv_path=root / "papers.csv",
                    plot_path=root / "plot.png",
                    run_root=root / "runs",
                    output_path=root / "bundle.json",
                    llm_settings={},
                    metrics=tracker,
                )
            academic_build.assert_called_once()
            themes.assert_not_called()
            records = tracker.snapshot()["timing"]["records"]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["stage"], "academic_map")
            self.assertEqual(records[0]["metadata"]["mode"], "incremental")


if __name__ == "__main__":
    unittest.main()
