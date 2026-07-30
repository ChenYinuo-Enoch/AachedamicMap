from __future__ import annotations

import hashlib
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"
sys.path.insert(0, str(METHODS))

from entity_resolution.candidates import CandidateCluster, discover_topk_candidates
from entity_resolution.canonicalization import canonicalize_profiles, clear_runtime_decisions
from entity_resolution.profiles import EntityProfile, build_entity_profiles


def profile(
    name: str,
    *,
    entity_type: str = "Method",
    contexts: list[str] | None = None,
) -> EntityProfile:
    key = hashlib.sha256(f"{entity_type}\0{name}".encode("utf-8")).hexdigest()
    return EntityProfile(
        key=key,
        name=name,
        entity_type=entity_type,
        aliases={name},
        paper_ids={"paper-1"},
        contexts=contexts or [f"A paper discusses {name}."],
        mention_count=1,
    )


def candidate(left: EntityProfile, right: EntityProfile, index: int = 0) -> CandidateCluster:
    return CandidateCluster(
        cluster_id=f"test:{index}",
        entity_type=left.entity_type,
        member_keys=tuple(sorted((left.key, right.key))),
        mean_similarity=0.99,
        source="name_topk+profile_topk",
        requires_manual_review=False,
        name_similarity=0.99,
        profile_similarity=0.95,
    )


def canonicalize(
    profiles: list[EntityProfile],
    candidates: list[CandidateCluster],
    cache_path: Path,
    provider,
):
    return canonicalize_profiles(
        profiles,
        candidates,
        existing_canonical_names=set(),
        cache_path=cache_path,
        cache_mode="use",
        model="test-model",
        schema_version="test-schema",
        algorithm_version="test-algorithm",
        rules_sha256="rules",
        base_url="",
        api_key="test",
        request_timeout=1,
        max_retries=1,
        retry_base_delay=0,
        retry_max_delay=0,
        pair_concurrency_min=1,
        pair_concurrency_max=2,
        decision_provider=provider,
        approved_decisions={},
    )


class DeepSeek10EntityResolutionTests(unittest.TestCase):
    def tearDown(self) -> None:
        clear_runtime_decisions()

    def test_profile_embedding_text_contains_name_type_context_and_neighbors(self):
        progress = {
            "all_keywords": {
                "1": {
                    "title": "A Large Language Model Study",
                    "academic_paper_id": "p1",
                    "keywords": ["Large Language Model", "Benchmark"],
                    "ontology": {
                        "Large Language Model": "Model",
                        "Benchmark": "Dataset",
                    },
                }
            },
            "all_structured_relationships": [
                {
                    "source": "Large Language Model",
                    "relation": "evaluated_on",
                    "target": "Benchmark",
                    "paper_id": "p1",
                    "evidence": "The Large Language Model is evaluated on Benchmark.",
                }
            ],
        }
        records = [
            {
                "paper_id": "p1",
                "title": "A Large Language Model Study",
                "abstract": "The Large Language Model is evaluated on Benchmark.",
                "top_theme": "Language",
            }
        ]
        profiles = build_entity_profiles(progress, records)
        model = next(item for item in profiles if item.name == "Large Language Model")
        text = model.embedding_text()
        self.assertIn("Name: Large Language Model", text)
        self.assertIn("Type: Model", text)
        self.assertIn("Paper categories: top_theme:Language", text)
        self.assertIn("Relation neighbors: Benchmark", text)

    def test_topk_unions_both_channels_without_crossing_types(self):
        alpha = profile("Alpha", entity_type="Method")
        beta = profile("Beta", entity_type="Method")
        dataset = profile("Alpha Data", entity_type="Dataset")
        profiles = [alpha, beta, dataset]
        name_vectors = {item.key: [1.0, 0.0] for item in profiles}
        profile_vectors = {
            alpha.key: [1.0, 0.0],
            beta.key: [0.8, 0.2],
            dataset.key: [1.0, 0.0],
        }
        clusters, report = discover_topk_candidates(
            profiles,
            profile_vectors,
            name_vectors,
            name_top_k=8,
            profile_top_k=8,
            name_min_similarity=0.60,
            profile_min_similarity=0.60,
        )
        self.assertEqual(len(clusters), 1)
        self.assertEqual(set(clusters[0].member_keys), {alpha.key, beta.key})
        self.assertEqual(report["overlap_pair_count"], 1)

    def test_high_embedding_similarity_still_requires_edc(self):
        left = profile("Alpha System")
        right = profile("Alpha Framework")
        calls: list[tuple[str, str]] = []

        def decide(a: EntityProfile, b: EntityProfile) -> str:
            calls.append((a.name, b.name))
            return "DIFFERENT"

        with tempfile.TemporaryDirectory() as temp:
            result = canonicalize(
                [left, right],
                [candidate(left, right)],
                Path(temp) / "decisions.sqlite3",
                decide,
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.decisions[0]["decision"], "DIFFERENT")
        self.assertEqual(result.alias_map, {})

    def test_explicit_abbreviation_is_same_without_edc(self):
        context = ["Large Language Model (LLM) is used in this study."]
        short = profile("LLM", entity_type="Model", contexts=context)
        long = profile("Large Language Model", entity_type="Model", contexts=context)

        def unexpected(*_args):
            raise AssertionError("EDC must not run for an explicit abbreviation")

        with tempfile.TemporaryDirectory() as temp:
            result = canonicalize(
                [short, long],
                [candidate(short, long)],
                Path(temp) / "decisions.sqlite3",
                unexpected,
            )
        self.assertEqual(result.alias_map["LLM"], "Large Language Model")
        self.assertEqual(result.llm_request_count, 0)

    def test_same_chain_cannot_create_a_transitive_group(self):
        items = [profile(name) for name in ("Alpha", "Beta", "Gamma", "Delta")]
        pairs = [
            candidate(items[0], items[1], 0),
            candidate(items[1], items[2], 1),
            candidate(items[2], items[3], 2),
        ]
        with tempfile.TemporaryDirectory() as temp:
            result = canonicalize(
                items,
                pairs,
                Path(temp) / "decisions.sqlite3",
                lambda *_args: "SAME",
            )
        self.assertLess(max(len(group) for group in result.groups.values()), 4)
        self.assertTrue(
            any(
                item["reason"] == "llm_same_requires_review"
                for item in result.review_queue
            )
        )
        self.assertFalse(any(item["applied"] for item in result.decisions))

    def test_context_aware_persistent_cache_reuses_the_decision(self):
        left = profile("Alpha System")
        right = profile("Beta System")
        calls = 0

        def first(*_args):
            nonlocal calls
            calls += 1
            return "RELATED"

        with tempfile.TemporaryDirectory() as temp:
            cache_path = Path(temp) / "decisions.sqlite3"
            canonicalize([left, right], [candidate(left, right)], cache_path, first)
            clear_runtime_decisions()

            def unexpected(*_args):
                raise AssertionError("persistent cache was not used")

            second = canonicalize(
                [left, right],
                [candidate(left, right)],
                cache_path,
                unexpected,
            )
        self.assertEqual(calls, 1)
        self.assertEqual(second.cache_hits, 1)

    def test_duplicate_candidate_pairs_are_requested_once_with_concurrency(self):
        items = [profile(name) for name in ("Alpha", "Bravo", "Charlie", "Delta")]
        pairs = [
            candidate(items[0], items[1], 0),
            candidate(items[0], items[1], 1),
            candidate(items[1], items[2], 2),
            candidate(items[2], items[3], 3),
        ]
        lock = threading.Lock()
        calls: set[tuple[str, str]] = set()
        active = 0
        peak = 0

        def decide(left: EntityProfile, right: EntityProfile) -> str:
            nonlocal active, peak
            pair = tuple(sorted((left.name, right.name)))
            with lock:
                self.assertNotIn(pair, calls)
                calls.add(pair)
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.02)
                return "DIFFERENT"
            finally:
                with lock:
                    active -= 1

        with tempfile.TemporaryDirectory() as temp:
            canonicalize_profiles(
                items,
                pairs,
                existing_canonical_names=set(),
                cache_path=Path(temp) / "decisions.sqlite3",
                cache_mode="use",
                model="test-model",
                schema_version="test-schema",
                algorithm_version="test-algorithm",
                rules_sha256="rules",
                base_url="",
                api_key="test",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                pair_concurrency_min=4,
                pair_concurrency_max=8,
                decision_provider=decide,
                approved_decisions={},
            )
        self.assertEqual(len(calls), 3)
        self.assertGreaterEqual(peak, 2)


if __name__ == "__main__":
    unittest.main()
