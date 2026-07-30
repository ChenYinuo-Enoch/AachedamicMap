from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import threading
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

from pipeline_metrics import PipelineMetrics
from synonym_cache import SynonymDecisionCache, decision_key
import synonym_detector
from unified_pipeline import validate_pipeline_outputs


class FakeCompletions:
    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls = 0
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()

    def create(self, **kwargs):
        with self.lock:
            self.calls += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            user = kwargs["messages"][-1]["content"]
            label = "SAME" if "Alias" in user else "DIFFERENT"
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1, total_tokens=11),
                choices=[SimpleNamespace(message=SimpleNamespace(content=label))],
            )
        finally:
            with self.lock:
                self.active -= 1


class FakeClient:
    def __init__(self, delay: float = 0.0):
        self.completions = FakeCompletions(delay)
        self.chat = SimpleNamespace(completions=self.completions)


def pair(left: str, right: str, score: float = 0.7) -> dict:
    return {"term_a": left, "term_b": right, "score": score, "route": "llm"}


class PerformancePipelineTests(unittest.TestCase):
    def tearDown(self):
        synonym_detector.configure(cache_mode="off", cache_path=None)
        synonym_detector.clear_runtime_decisions()
        synonym_detector.set_progress_callback(None)

    def test_cache_key_is_symmetric_and_namespaced(self):
        common = {
            "model": "model-a",
            "entity_type": "Method",
            "prompt_hash": "prompt",
            "rules_hash": "rules",
        }
        forward = decision_key(term_a="A", term_b="B", **common)[0]
        reverse = decision_key(term_a="B", term_b="A", **common)[0]
        other_model = decision_key(term_a="A", term_b="B", **{**common, "model": "model-b"})[0]
        other_type = decision_key(term_a="A", term_b="B", **{**common, "entity_type": "Task"})[0]
        self.assertEqual(forward, reverse)
        self.assertNotEqual(forward, other_model)
        self.assertNotEqual(forward, other_type)

    def test_persistent_cache_and_runtime_deduplication(self):
        with tempfile.TemporaryDirectory() as temp:
            cache_path = Path(temp) / "decisions.sqlite3"
            client = FakeClient()
            synonym_detector.configure(
                model_name="test-model",
                cache_path=str(cache_path),
                cache_mode="use",
                pair_concurrency_min=4,
                pair_concurrency_max=4,
                chat_base_url="",
                chat_api_key="",
            )
            synonym_detector.clear_runtime_decisions()
            inputs = [pair("A", "B"), pair("B", "A"), pair("Alias", "Alias Long")]
            first = synonym_detector.judge_candidate_pairs_with_llm(
                client, inputs, entity_type="Method"
            )
            self.assertEqual(client.completions.calls, 2)
            self.assertEqual([item["label"] for item in first], ["DIFFERENT", "DIFFERENT", "SAME"])

            synonym_detector.clear_runtime_decisions()
            second = synonym_detector.judge_candidate_pairs_with_llm(
                client, inputs, entity_type="Method"
            )
            self.assertEqual(client.completions.calls, 2)
            self.assertTrue(all(item["via"] == "cache" for item in second))

            connection = sqlite3.connect(cache_path)
            try:
                rows = connection.execute(
                    "SELECT label, model, term_a, term_b FROM pair_decisions ORDER BY term_a"
                ).fetchall()
                columns = [item[1] for item in connection.execute("PRAGMA table_info(pair_decisions)")]
            finally:
                connection.close()
            self.assertEqual(len(rows), 2)
            self.assertNotIn("api_key", columns)
            self.assertNotIn("raw_output", columns)
            synonym_detector.configure(cache_mode="off")

    def test_refresh_and_off_modes(self):
        with tempfile.TemporaryDirectory() as temp:
            cache_path = Path(temp) / "decisions.sqlite3"
            seed = SynonymDecisionCache(cache_path, "use")
            key, left, right = decision_key(
                model="test-model",
                entity_type="Method",
                term_a="A",
                term_b="B",
                prompt_hash="unused",
                rules_hash="unused",
            )
            seed.put(
                cache_key=key,
                model="test-model",
                entity_type="Method",
                term_a=left,
                term_b=right,
                prompt_hash="unused",
                rules_hash="unused",
                label="SAME",
            )
            seed.close()

            client = FakeClient()
            synonym_detector.configure(
                model_name="test-model",
                cache_path=str(cache_path),
                cache_mode="refresh",
                pair_concurrency_min=4,
                pair_concurrency_max=4,
                chat_base_url="",
                chat_api_key="",
            )
            synonym_detector.clear_runtime_decisions()
            synonym_detector.judge_candidate_pairs_with_llm(client, [pair("A", "B")], "Method")
            self.assertEqual(client.completions.calls, 1)

            synonym_detector.configure(cache_mode="off", cache_path=None)
            synonym_detector.clear_runtime_decisions()
            synonym_detector.judge_candidate_pairs_with_llm(client, [pair("A", "B")], "Method")
            self.assertEqual(client.completions.calls, 2)

    def test_adaptive_concurrency_grows_after_success_streak(self):
        client = FakeClient(delay=0.01)
        synonym_detector.configure(
            model_name="test-model",
            cache_mode="off",
            cache_path=None,
            pair_concurrency_min=4,
            pair_concurrency_max=8,
            chat_base_url="",
            chat_api_key="",
        )
        synonym_detector.clear_runtime_decisions()
        inputs = [pair(f"A-{index}", f"B-{index}") for index in range(48)]
        results = synonym_detector.judge_candidate_pairs_with_llm(client, inputs, "Method")
        self.assertEqual(len(results), 48)
        self.assertEqual(client.completions.calls, 48)
        self.assertGreaterEqual(client.completions.peak, 5)
        self.assertLessEqual(client.completions.peak, 8)

    def test_rate_limit_honors_retry_after_and_keeps_result(self):
        client = FakeClient()
        create = client.completions.create
        attempts = 0

        def flaky_create(**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                error = RuntimeError("429 rate limited")
                error.response = SimpleNamespace(headers={"Retry-After": "7"})
                raise error
            return create(**kwargs)

        client.chat.completions.create = flaky_create
        synonym_detector.configure(
            model_name="test-model",
            cache_mode="off",
            cache_path=None,
            pair_concurrency_min=4,
            pair_concurrency_max=8,
            chat_base_url="",
            chat_api_key="",
        )
        with patch.object(synonym_detector.time, "sleep") as sleeper:
            result = synonym_detector.judge_candidate_pairs_with_llm(
                client, [pair("A", "B")], "Method"
            )
        self.assertEqual(attempts, 2)
        self.assertEqual(result[0]["label"], "DIFFERENT")
        sleeper.assert_any_call(7.0)

    def test_fallback_decision_is_not_persisted(self):
        with tempfile.TemporaryDirectory() as temp:
            cache_path = Path(temp) / "decisions.sqlite3"
            client = FakeClient()

            def invalid_create(**kwargs):
                client.completions.calls += 1
                return SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=2, completion_tokens=1, total_tokens=3),
                    choices=[SimpleNamespace(message=SimpleNamespace(content="uncertain"))],
                )

            client.chat.completions.create = invalid_create
            synonym_detector.configure(
                model_name="test-model",
                cache_path=str(cache_path),
                cache_mode="use",
                pair_concurrency_min=4,
                pair_concurrency_max=4,
                chat_base_url="",
                chat_api_key="",
            )
            with patch.object(synonym_detector.time, "sleep"):
                result = synonym_detector.judge_candidate_pairs_with_llm(
                    client, [pair("A", "B")], "Method"
                )
            self.assertTrue(result[0]["fallback"])
            synonym_detector.configure(cache_mode="off", cache_path=None)
            connection = sqlite3.connect(cache_path)
            try:
                count = connection.execute("SELECT COUNT(*) FROM pair_decisions").fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(count, 0)

    def test_metrics_json_recomputes_stage_totals(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metrics.json"
            tracker = PipelineMetrics(
                path,
                mode="full",
                config={"model": "test", "paper_workers": 4},
                run_id="run-1",
            )
            stage = tracker.begin_stage("paper_relationship_extraction")
            tracker.finish_stage(
                stage,
                {
                    "logical_requests": 2,
                    "http_attempts": 3,
                    "successful_requests": 2,
                    "retries": 1,
                    "total_tokens": 22,
                    "prompt_tokens": 20,
                    "completion_tokens": 2,
                },
            )
            tracker.finish("completed")
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "completed")
            self.assertEqual(payload["totals"]["logical_requests"], 2)
            self.assertEqual(payload["totals"]["retries"], 1)
            self.assertEqual(payload["totals"]["total_tokens"], 22)

    def test_pipeline_quality_validation_checks_relationship_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            structured_path = root / "structured.json"
            taxonomy_path = root / "taxonomy.json"
            bundle_path = root / "bundle.json"
            structured = [{"paper_id": "paper-1"}]
            bundle = {
                "papers": structured,
                "entities": [
                    {"name": "A", "paper_ids": ["paper-1"]},
                    {"name": "B", "paper_ids": ["paper-1"]},
                ],
                "relationships": [
                    {"source": "A", "target": "B", "paper_ids": ["paper-1"]}
                ],
                "classification_graph": {},
                "method_graph": {},
                "entity_graph": {},
            }
            structured_path.write_text(json.dumps(structured), encoding="utf-8")
            taxonomy_path.write_text("{}", encoding="utf-8")
            bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
            report = validate_pipeline_outputs(bundle_path, structured_path, taxonomy_path)
            self.assertEqual(report["relationships"], 1)

            bundle["relationships"][0]["target"] = "A"
            bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "self_loops"):
                validate_pipeline_outputs(bundle_path, structured_path, taxonomy_path)


if __name__ == "__main__":
    unittest.main()
