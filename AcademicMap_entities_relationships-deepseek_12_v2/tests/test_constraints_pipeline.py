from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import yaml


ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(METHODS))

from kg_constraints.autoschema import discover_schema_candidates
from kg_constraints.bundle import build_constraint_bundle
from kg_constraints.cache import DecisionCache
from kg_constraints.candidates import (
    CandidateCluster,
    augment_with_name_embedding_candidates,
    discover_candidate_clusters,
)
from kg_constraints.canonicalization import CanonicalizationResult, canonicalize_profiles
from kg_constraints.community import CommunityResult, LeidenUnavailable, detect_profile_communities
from kg_constraints.config import ConstraintConfig, load_constraint_config
from kg_constraints.embeddings import (
    load_name_embeddings,
    load_profile_embeddings,
    name_embedding_cache_hash,
)
from kg_constraints.pipeline import _quality_gates, run_constraint_pipeline
from kg_constraints.profiles import EntityProfile
from kg_constraints.registry import CanonicalRegistry
from kg_constraints.relation_normalization import review_ambiguous_relations
from kg_constraints.schema import load_schema_catalog
from kg_constraints.validation import validate_run_progress
from academicmap_pipeline.bundle_stage import build_indexes
from academicmap_pipeline.constraint_stage import rebuild_constrained_theme_views
from unified_pipeline import (
    constraint_publication_inputs,
    run_constraint_outputs,
    validate_pipeline_outputs,
)


def profile(
    key: str,
    name: str,
    entity_type: str = "Method",
    *,
    papers: set[str] | None = None,
    taxonomy: set[str] | None = None,
    aliases: set[str] | None = None,
) -> EntityProfile:
    item = EntityProfile(
        key=key,
        name=name,
        entity_type=entity_type,
        aliases=set(aliases or {name}),
        paper_ids=set(papers or {"p1"}),
        contexts=[f"Context for {name}"],
        mention_count=1,
    )
    item.taxonomy_counts.update(taxonomy or {"top_theme:test"})
    return item


def synthetic_progress() -> dict:
    return {
        "completed_indices": [1],
        "all_keywords": {
            "1": {
                "title": "Alpha uses Beta",
                "academic_paper_id": "p1",
                "keywords": ["Alpha", "Beta"],
                "ontology": {"Alpha": "Model", "Beta": "Method"},
            }
        },
        "all_relationships": ["Alpha uses Beta."],
        "all_structured_relationships": [
            {
                "source": "Alpha",
                "relation": "uses",
                "target": "Beta",
                "statement": "Alpha uses Beta.",
                "evidence": "Alpha uses Beta",
                "paper_id": "p1",
                "paper_ids": ["p1"],
            },
            {
                "source": "Alpha",
                "relation": "uses",
                "target": "Beta",
                "statement": "Alpha uses Beta.",
                "evidence": "fabricated sentence",
                "paper_id": "p1",
                "paper_ids": ["p1"],
            },
        ],
        "rejected_relationships": [],
    }


class ConstraintPipelineTests(unittest.TestCase):
    def test_papers_by_entity_index_merges_case_only_name_keys(self):
        indexes = build_indexes(
            papers=[],
            relationships=[],
            entities=[
                {
                    "name": "forecasting accuracy",
                    "type": "Performance_Qualitative",
                    "paper_ids": ["p-new"],
                },
                {
                    "name": "Forecasting Accuracy",
                    "type": "Performance_Quantitative",
                    "paper_ids": ["p-old"],
                },
            ],
        )

        papers_by_entity = indexes["papers_by_entity"]
        self.assertEqual(
            papers_by_entity,
            {"Forecasting Accuracy": ["p-new", "p-old"]},
        )
        self.assertEqual(
            len({key.casefold() for key in papers_by_entity}),
            len(papers_by_entity),
        )

    def test_constrained_theme_views_remove_case_only_synonym_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            output_path = Path(temp) / "candidate.json"
            output_path.write_text(
                json.dumps(
                    {
                        "papers": [
                            {
                                "paper_id": "p1",
                                "taxonomy": {"top_theme": "Theme A"},
                            }
                        ],
                        "entities": [
                            {
                                "id": "entity:llm",
                                "name": "LLM",
                                "type": "Model",
                                "paper_ids": ["p1"],
                                "aliases": [
                                    "Large language models",
                                    "Large Language Models",
                                ],
                            }
                        ],
                        "relationships": [],
                        "rejected_relationships": [],
                    }
                ),
                encoding="utf-8",
            )

            rebuild_constrained_theme_views(output_path)

            candidate = json.loads(output_path.read_text(encoding="utf-8"))
            synonym_map = candidate["theme_bundles"]["Theme A"]["synonym_map"]
            self.assertEqual(len(synonym_map), 1)
            self.assertEqual(
                len({key.casefold() for key in synonym_map}),
                len(synonym_map),
            )

    def test_constraint_quality_gate_checks_paper_and_graph_references(self):
        bundle = {
            "papers": [{"paper_id": "p1"}],
            "entities": [
                {"id": "entity:a", "paper_ids": ["p1"]},
                {"id": "entity:b", "paper_ids": ["unknown"]},
            ],
            "relationships": [
                {
                    "source_id": "entity:a",
                    "target_id": "entity:b",
                    "paper_ids": ["unknown"],
                }
            ],
            "graph": {
                "nodes": [{"id": "A"}],
                "edges": [{"from": "A", "to": "missing"}],
            },
        }
        result = _quality_gates(bundle, {"p1"})
        self.assertFalse(result["passed"])
        self.assertEqual(result["unknown_entity_paper_ids"], 1)
        self.assertEqual(result["unknown_relationship_paper_ids"], 1)
        self.assertEqual(result["incomplete_graph_references"], 1)

    def test_only_enforce_can_publish_the_constrained_bundle(self):
        baseline = Path("baseline.json")
        constrained = Path("constrained.json")
        themes = [{"name": "baseline-theme"}]
        for mode in ("off", "shadow"):
            selected_cross, selected_themes = constraint_publication_inputs(
                mode, baseline, constrained, themes
            )
            self.assertEqual(selected_cross, baseline)
            self.assertIs(selected_themes, themes)
        selected_cross, selected_themes = constraint_publication_inputs(
            "enforce", baseline, constrained, themes
        )
        self.assertEqual(selected_cross, constrained)
        self.assertEqual(selected_themes, [])
        with self.assertRaises(ValueError):
            constraint_publication_inputs("unknown", baseline, constrained, themes)

    def test_prompt_ontology_and_rule_hashes_match_deepseek6_manifest(self):
        baseline_manifest = json.loads(
            (ROOT / "BASELINE_MANIFEST.json").read_text(encoding="utf-8-sig")
        )
        ontology_manifest = json.loads(
            (ROOT / "ONTOLOGY_CHANGE_MANIFEST.json").read_text(encoding="utf-8-sig")
        )
        protected = [
            item
            for item in baseline_manifest["files"]
            if any(
                marker in Path(item["path"]).name.casefold()
                for marker in ("prompt", "ontology", "rules")
            )
        ]
        self.assertTrue(protected)
        changed_hashes = ontology_manifest["current_sha256"]
        allowed_changes = {
            "ontology_entities.yaml": changed_hashes["entity_ontology"],
            "ontology_relations.yaml": changed_hashes["relation_ontology"],
            "single_extraction_prompt.txt": changed_hashes["extraction_prompt"],
        }
        for item in protected:
            path = ROOT / item["path"]
            if path.name == "single_extraction_prompt.txt" and not path.is_file():
                path = METHODS / "resources" / "single_extraction_prompt.txt"
            self.assertTrue(path.is_file(), item["path"])
            expected = allowed_changes.get(path.name, item["sha256"])
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                expected,
                item["path"],
            )

    def test_decision_cache_stores_only_valid_audit_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "decisions.sqlite3"
            key = DecisionCache.key(
                model="model-a",
                entity_type="Method",
                left_name="Alpha",
                right_name="Beta",
                left_context_sha256="left-context-hash",
                right_context_sha256="right-context-hash",
                schema_version="schema",
                prompt_sha256="prompt",
                algorithm_version="v1",
            )
            with DecisionCache(path) as cache:
                cache.put(
                    key,
                    model="model-a",
                    entity_type="Method",
                    left_name="Alpha",
                    right_name="Beta",
                    decision="SAME",
                )
                with self.assertRaises(ValueError):
                    cache.put(
                        "invalid",
                        model="model-a",
                        entity_type="Method",
                        left_name="Alpha",
                        right_name="Beta",
                        decision="MODEL_REASONING_TEXT",
                    )
            connection = sqlite3.connect(path)
            try:
                columns = {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(decisions)")
                }
                rows = connection.execute(
                    "SELECT decision FROM decisions ORDER BY cache_key"
                ).fetchall()
            finally:
                connection.close()
            self.assertEqual(rows, [("SAME",)])
            self.assertFalse(
                columns
                & {
                    "api_key",
                    "abstract",
                    "paper_abstract",
                    "reasoning",
                    "model_reasoning",
                }
            )

    def test_default_config_is_shadow_local(self):
        config = load_constraint_config()
        self.assertEqual(config.constraint_mode, "shadow")
        self.assertEqual(config.schema_discovery_mode, "local")
        self.assertTrue(config.name_embedding_enabled)
        rules = yaml.safe_load(
            (METHODS / "synonym_decision_rules.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(
            config.name_embedding_review_threshold,
            float(rules["thresholds"]["llm_review"]),
        )
        self.assertEqual(
            config.name_embedding_high_threshold,
            float(rules["thresholds"]["auto_same"]),
        )

    def test_name_embedding_thresholds_are_validated(self):
        with self.assertRaises(ValueError):
            ConstraintConfig(
                name_embedding_review_threshold=0.90,
                name_embedding_high_threshold=0.80,
            ).validate()

    def test_hard_validation_preserves_raw_and_quarantines_bad_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            theme = root / "theme-a"
            methods = theme / "methods_run"
            methods.mkdir(parents=True)
            (theme / "theme_meta.json").write_text(
                json.dumps({"top_theme": "Theme A"}), encoding="utf-8"
            )
            progress = synthetic_progress()
            raw_path = methods / "progress.json"
            raw_path.write_text(json.dumps(progress), encoding="utf-8")
            schema = load_schema_catalog(
                METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
            )
            result = validate_run_progress(
                root,
                [
                    {
                        "paper_id": "p1",
                        "title": "Alpha uses Beta",
                        "abstract": "We show that Alpha uses Beta in the system.",
                    }
                ],
                schema,
            )
            self.assertEqual(result.accepted_relation_count, 1)
            self.assertEqual(len(result.quarantine), 1)
            self.assertIn(
                "evidence_not_in_title_or_abstract",
                result.quarantine[0]["failed_rules"],
            )
            self.assertEqual(json.loads(raw_path.read_text(encoding="utf-8")), progress)
            self.assertTrue((methods / "progress.constrained.json").is_file())

    def test_hard_validation_accepts_noncontiguous_evidence_parts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            theme = root / "theme-a"
            methods = theme / "methods_run"
            methods.mkdir(parents=True)
            (theme / "theme_meta.json").write_text(
                json.dumps({"top_theme": "Theme A"}), encoding="utf-8"
            )
            progress = synthetic_progress()
            progress["all_structured_relationships"] = [
                {
                    **progress["all_structured_relationships"][0],
                    "evidence": ["Alpha is evaluated", "Beta is selected"],
                }
            ]
            (methods / "progress.json").write_text(
                json.dumps(progress), encoding="utf-8"
            )
            schema = load_schema_catalog(
                METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
            )
            result = validate_run_progress(
                root,
                [
                    {
                        "paper_id": "p1",
                        "title": "Alpha uses Beta",
                        "abstract": (
                            "Alpha is evaluated in the first experiment. "
                            "Later, Beta is selected for the architecture."
                        ),
                    }
                ],
                schema,
            )
            self.assertEqual(result.accepted_relation_count, 0)
            self.assertEqual(len(result.quarantine), 1)
            self.assertIn("evidence_span_unverified", result.quarantine[0]["failed_rules"])

    def test_hard_validation_rejects_untyped_relationship_endpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            theme = root / "theme-a"
            methods = theme / "methods_run"
            methods.mkdir(parents=True)
            (theme / "theme_meta.json").write_text(
                json.dumps({"top_theme": "Theme A"}), encoding="utf-8"
            )
            progress = synthetic_progress()
            progress["all_structured_relationships"] = progress[
                "all_structured_relationships"
            ][:1]
            progress["all_keywords"]["1"]["ontology"].pop("Beta")
            (methods / "progress.json").write_text(
                json.dumps(progress), encoding="utf-8"
            )
            schema = load_schema_catalog(
                METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
            )
            result = validate_run_progress(
                root,
                [
                    {
                        "paper_id": "p1",
                        "title": "Alpha uses Beta",
                        "abstract": "Alpha uses Beta in our architecture.",
                    }
                ],
                schema,
            )
            self.assertEqual(result.accepted_relation_count, 0)
            self.assertIn("missing_target_type", result.quarantine[0]["failed_rules"])

    def test_decision_cache_key_is_symmetric_and_context_namespaced(self):
        common = {
            "model": "model-a",
            "entity_type": "Method",
            "schema_version": "schema",
            "prompt_sha256": "prompt",
            "algorithm_version": "v1",
        }
        forward = DecisionCache.key(
            left_name="A",
            right_name="B",
            left_context_sha256="ctx-a",
            right_context_sha256="ctx-b",
            **common,
        )
        reverse = DecisionCache.key(
            left_name="B",
            right_name="A",
            left_context_sha256="ctx-b",
            right_context_sha256="ctx-a",
            **common,
        )
        changed_context = DecisionCache.key(
            left_name="A",
            right_name="B",
            left_context_sha256="ctx-a-2",
            right_context_sha256="ctx-b",
            **common,
        )
        self.assertEqual(forward, reverse)
        self.assertNotEqual(forward, changed_context)

        same_name_forward = DecisionCache.key(
            left_name="A",
            right_name="A",
            left_context_sha256="ctx-1",
            right_context_sha256="ctx-2",
            **common,
        )
        same_name_reverse = DecisionCache.key(
            left_name="A",
            right_name="A",
            left_context_sha256="ctx-2",
            right_context_sha256="ctx-1",
            **common,
        )
        self.assertEqual(same_name_forward, same_name_reverse)

    def test_existing_baseline_canonical_name_wins_first_release_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            alpha = profile("alpha", "Alpha Method")
            beta = profile("beta", "Beta Method")
            alpha.paper_ids.update({"p2", "p3", "p4"})
            alpha.mention_count = 4
            cluster = CandidateCluster(
                "one", "Method", ("alpha", "beta"), 0.9, "dbscan", False
            )
            result = canonicalize_profiles(
                [alpha, beta],
                [cluster],
                preliminary_communities={},
                existing_canonical_names={("betamethod", "Method")},
                cache_path=Path(temp) / "decisions.sqlite3",
                model="fake",
                schema_version="schema",
                algorithm_version="v1",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                decision_provider=lambda left, right: "SAME",
                auto_apply_llm_only_same=True,
                profile_only_can_produce_same=True,
                name_channel_required_for_same=False,
                require_head_term_compatibility=False,
                require_second_pass_contradiction_check=False,
            )
            self.assertEqual(result.canonical_by_profile["alpha"], "beta")
            self.assertEqual(result.groups, {"beta": ["alpha", "beta"]})

    def test_no_chain_guard_blocks_transitive_merge(self):
        with tempfile.TemporaryDirectory() as temp:
            items = [profile("a", "A"), profile("b", "B"), profile("c", "C")]
            items[1].mention_count = 3
            clusters = [
                CandidateCluster("one", "Method", ("a", "b"), 0.9, "dbscan", False),
                CandidateCluster("two", "Method", ("b", "c"), 0.9, "dbscan", False),
            ]
            result = canonicalize_profiles(
                items,
                clusters,
                preliminary_communities={},
                existing_canonical_names={("a", "Method")},
                cache_path=Path(temp) / "decisions.sqlite3",
                model="fake",
                schema_version="schema",
                algorithm_version="v1",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                decision_provider=lambda left, right: "SAME",
                auto_apply_llm_only_same=True,
                profile_only_can_produce_same=True,
                name_channel_required_for_same=False,
                require_head_term_compatibility=False,
                require_second_pass_contradiction_check=False,
            )
            self.assertEqual(result.canonical_by_profile["b"], "a")
            self.assertEqual(result.canonical_by_profile["c"], "c")
            self.assertTrue(
                any(
                    item.get("reason") == "missing_direct_same_to_canonical"
                    for item in result.review_queue
                )
            )

    def test_community_membership_does_not_veto_entity_decision(self):
        with tempfile.TemporaryDirectory() as temp:
            left = profile("a", "Alpha Method", taxonomy={"top_theme:a"})
            right = profile("b", "Alpha Technique", taxonomy={"top_theme:b"})
            cluster = CandidateCluster("one", "Method", ("a", "b"), 0.9, "dbscan", False)
            result = canonicalize_profiles(
                [left, right],
                [cluster],
                preliminary_communities={"a": "c1", "b": "c2"},
                existing_canonical_names={("alphamethod", "Method")},
                cache_path=Path(temp) / "decisions.sqlite3",
                model="fake",
                schema_version="schema",
                algorithm_version="v1",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                decision_provider=lambda left, right: "SAME",
                auto_apply_llm_only_same=True,
                profile_only_can_produce_same=True,
                name_channel_required_for_same=False,
                require_head_term_compatibility=False,
                require_second_pass_contradiction_check=False,
            )
            self.assertEqual(result.canonical_by_profile["b"], "a")
            self.assertEqual(result.decisions[0]["decision"], "SAME")
            self.assertFalse(result.decisions[0]["community_conflict"])

    def test_high_embedding_similarity_only_creates_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            items = [profile("a", "Alpha Method"), profile("b", "Beta Method")]
            clusters, _ = discover_candidate_clusters(
                items,
                {"a": [1.0, 0.0], "b": [0.999, 0.001]},
                eps=0.4,
                min_samples=2,
                max_cluster_size=20,
            )
            self.assertEqual(len(clusters), 1)
            result = canonicalize_profiles(
                items,
                clusters,
                preliminary_communities={},
                existing_canonical_names=set(),
                cache_path=Path(temp) / "decisions.sqlite3",
                model="fake",
                schema_version="schema",
                algorithm_version="v1",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                decision_provider=lambda left, right: "DIFFERENT",
            )
            self.assertEqual(result.canonical_by_profile, {"a": "a", "b": "b"})

    def test_name_embedding_adds_candidate_but_never_auto_merges(self):
        with tempfile.TemporaryDirectory() as temp:
            items = [
                profile("a", "Alpha Method"),
                profile("b", "Alpha Technique"),
            ]
            clusters, report = augment_with_name_embedding_candidates(
                items,
                {"a": [1.0, 0.0], "b": [0.0, 1.0]},
                {"a": [1.0, 0.0], "b": [0.999, 0.001]},
                [],
                review_threshold=0.60,
                high_threshold=0.85,
            )
            self.assertEqual(len(clusters), 1)
            self.assertEqual(clusters[0].source, "name_embedding")
            self.assertEqual(clusters[0].name_route, "high_name_similarity")
            self.assertEqual(report["name_only_added_pair_count"], 1)
            calls = 0

            def decide(left, right):
                nonlocal calls
                calls += 1
                return "DIFFERENT"

            result = canonicalize_profiles(
                items,
                clusters,
                preliminary_communities={},
                existing_canonical_names=set(),
                cache_path=Path(temp) / "decisions.sqlite3",
                model="fake",
                schema_version="schema",
                algorithm_version="v1",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                decision_provider=decide,
            )
            self.assertEqual(calls, 1)
            self.assertEqual(result.canonical_by_profile, {"a": "a", "b": "b"})
            self.assertEqual(
                result.decisions[0]["candidate_sources"], ["name_embedding"]
            )

    def test_dual_candidate_channels_are_deduplicated(self):
        items = [profile("a", "Alpha Method"), profile("b", "Alpha Technique")]
        existing = [
            CandidateCluster(
                "profile-cluster",
                "Method",
                ("a", "b"),
                0.82,
                "dbscan",
                False,
            )
        ]
        clusters, report = augment_with_name_embedding_candidates(
            items,
            {"a": [1.0, 0.0], "b": [0.82, 0.18]},
            {"a": [1.0, 0.0], "b": [0.99, 0.01]},
            existing,
            review_threshold=0.60,
            high_threshold=0.85,
        )
        self.assertEqual(clusters, existing)
        self.assertEqual(report["profile_candidate_pair_count"], 1)
        self.assertEqual(report["name_candidate_pair_count"], 1)
        self.assertEqual(report["overlap_pair_count"], 1)
        self.assertEqual(report["name_only_added_pair_count"], 0)
        self.assertEqual(report["unique_candidate_pair_count"], 1)

    def test_profile_only_candidate_is_retained_and_types_are_isolated(self):
        items = [
            profile("a", "Alpha", "Method"),
            profile("b", "Beta", "Method"),
            profile("c", "Alpha", "Model"),
        ]
        existing = [
            CandidateCluster("profile", "Method", ("a", "b"), 0.9, "dbscan", False)
        ]
        clusters, report = augment_with_name_embedding_candidates(
            items,
            {"a": [1.0, 0.0], "b": [0.9, 0.1], "c": [1.0, 0.0]},
            {"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [1.0, 0.0]},
            existing,
            review_threshold=0.60,
            high_threshold=0.85,
        )
        self.assertEqual(clusters, existing)
        self.assertEqual(report["name_candidate_pair_count"], 0)
        self.assertEqual(report["profile_candidate_pair_count"], 1)

    def test_name_embeddings_use_a_separate_persistent_cache_namespace(self):
        with tempfile.TemporaryDirectory() as temp:
            cache_path = Path(temp) / "embeddings.sqlite3"
            items = [
                profile("method", "Shared Name", "Method"),
                profile("model", "Shared Name", "Model"),
            ]
            calls: list[list[str]] = []

            def provider(texts):
                calls.append(list(texts))
                return [[1.0, 0.0] for _ in texts]

            vectors, stats = load_name_embeddings(
                items,
                cache_path=cache_path,
                model="fake-embedding",
                algorithm_version="name-candidates-v1",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                provider=provider,
            )
            self.assertEqual(set(vectors), {"method", "model"})
            self.assertEqual(calls, [["Shared Name"]])
            self.assertEqual(stats["embedded"], 1)
            self.assertEqual(stats["runtime_reuses"], 1)

            load_profile_embeddings(
                [items[0]],
                cache_path=cache_path,
                model="fake-embedding",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                provider=lambda texts: [[0.0, 1.0] for _ in texts],
            )
            self.assertNotEqual(
                name_embedding_cache_hash("Shared Name", "name-candidates-v1"),
                items[0].profile_hash(),
            )
            connection = sqlite3.connect(cache_path)
            try:
                self.assertEqual(
                    connection.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0],
                    2,
                )
            finally:
                connection.close()

            second_calls = 0

            def should_not_run(texts):
                nonlocal second_calls
                second_calls += 1
                raise AssertionError("name embedding cache was not reused")

            _, second_stats = load_name_embeddings(
                items,
                cache_path=cache_path,
                model="fake-embedding",
                algorithm_version="name-candidates-v1",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                provider=should_not_run,
            )
            self.assertEqual(second_calls, 0)
            self.assertEqual(second_stats["cache_hits"], 1)

    def test_registry_id_survives_canonical_name_change(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "registry.sqlite3"
            first = profile(
                "long",
                "Large Language Model",
                "Model",
                aliases={"Large Language Model", "LLM"},
            )
            first_result = CanonicalizationResult(
                canonical_by_profile={"long": "long"},
                groups={"long": ["long"]},
                alias_map={"LLM": "Large Language Model"},
                decisions=[],
                ambiguous_clusters=[],
                cache_hits=0,
                llm_failures=0,
            )
            with CanonicalRegistry(path) as registry:
                registered = registry.register(
                    [first],
                    first_result,
                    baseline_entities=[],
                    schema_version="schema",
                    algorithm_version="v1",
                    model="fake",
                    release_id="r1",
                )
                original_id = registered.entities[0].canonical_id
            renamed = profile("short", "LLM", "Model", aliases={"LLM"})
            second_result = CanonicalizationResult(
                canonical_by_profile={"short": "short"},
                groups={"short": ["short"]},
                alias_map={},
                decisions=[],
                ambiguous_clusters=[],
                cache_hits=0,
                llm_failures=0,
            )
            with CanonicalRegistry(path) as registry:
                registered = registry.register(
                    [renamed],
                    second_result,
                    baseline_entities=[],
                    schema_version="schema",
                    algorithm_version="v1",
                    model="fake",
                    release_id="r2",
                )
            self.assertEqual(registered.entities[0].canonical_id, original_id)
            self.assertEqual(registered.entities[0].canonical_name, "LLM")

    def test_ambiguous_relation_review_is_domain_range_limited_to_five(self):
        with tempfile.TemporaryDirectory() as temp:
            seen: list[list[dict[str, str]]] = []
            schema = load_schema_catalog(
                METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
            )
            quarantine = [
                {
                    "theme": "Theme A",
                    "paper_id": "p1",
                    "source": "Alpha Method",
                    "source_type": "Method",
                    "original_relation": "leverages_special",
                    "relation": "leverages_special",
                    "target": "Beta Model",
                    "target_type": "Model",
                    "evidence": "Alpha Method leverages Beta Model.",
                    "failed_rules": ["unknown_relation"],
                    "original": {
                        "source": "Alpha Method",
                        "relation": "leverages_special",
                        "target": "Beta Model",
                        "paper_id": "p1",
                        "evidence": "Alpha Method leverages Beta Model.",
                    },
                }
            ]

            def choose(item, candidates):
                seen.append(candidates)
                self.assertTrue(
                    all(
                        schema.domain_range_valid(
                            candidate["relation"], "Method", "Model"
                        )
                        for candidate in candidates
                    )
                )
                return candidates[0]["relation"]

            result = review_ambiguous_relations(
                {"all_structured_relationships": [], "all_relationships": []},
                quarantine,
                schema=schema,
                cache_path=Path(temp) / "decisions.sqlite3",
                candidate_limit=5,
                model="fake",
                schema_version=schema.version,
                algorithm_version="v1",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                provider=choose,
            )
            self.assertLessEqual(len(seen[0]), 5)
            self.assertEqual(
                result.recovered[0]["canonical_relation"],
                seen[0][0]["relation"],
            )
            self.assertFalse(result.quarantine)

    def test_shadow_pipeline_writes_candidate_without_touching_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_root = root / "runs"
            theme = run_root / "theme-a"
            methods = theme / "methods_run"
            methods.mkdir(parents=True)
            (theme / "theme_meta.json").write_text(
                json.dumps({"top_theme": "Theme A"}), encoding="utf-8"
            )
            progress = synthetic_progress()
            progress["all_structured_relationships"] = progress[
                "all_structured_relationships"
            ][:1]
            (methods / "progress.json").write_text(json.dumps(progress), encoding="utf-8")
            structured_path = root / "structured.json"
            structured_path.write_text(
                json.dumps(
                    [
                        {
                            "paper_id": "p1",
                            "title": "Alpha uses Beta",
                            "abstract": "Alpha uses Beta in our architecture.",
                            "top_theme": "Theme A",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            baseline_path = root / "baseline.json"
            baseline_payload = {
                "papers": [{"paper_id": "p1"}],
                "entities": [
                    {"id": "entity:alpha", "name": "Alpha", "type": "Model"},
                    {"id": "entity:beta", "name": "Beta", "type": "Method"},
                ],
                "relationships": [],
                "synonym_map": {},
                "quality_report": {},
            }
            baseline_path.write_text(json.dumps(baseline_payload), encoding="utf-8")
            result = run_constraint_pipeline(
                run_root=run_root,
                structured_path=structured_path,
                baseline_cross_bundle_path=baseline_path,
                output_dir=root / "constraints",
                config=ConstraintConfig(
                    constraint_mode="shadow",
                    schema_discovery_mode="local",
                    approved_schema_path=str(
                        METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
                    ),
                    embedding_cache_path=str(root / "embedding.sqlite3"),
                    decision_cache_path=str(root / "decisions.sqlite3"),
                ),
                llm_settings={
                    "model": "fake",
                    "embedding_model": "fake-embedding",
                    "timeout": 1,
                },
                embedding_provider=lambda texts: [[1.0, float(index)] for index, _ in enumerate(texts)],
                schema_suggestion_provider=lambda *_: (_ for _ in ()).throw(
                    AssertionError("AutoSchema must not run in the main pipeline")
                ),
            )
            candidate = json.loads(result.candidate_cross_bundle_path.read_text(encoding="utf-8"))
            self.assertEqual(len(candidate["relationships"]), 1)
            self.assertTrue(candidate["relationships"][0]["source_id"])
            self.assertEqual(json.loads(baseline_path.read_text(encoding="utf-8")), baseline_payload)
            self.assertTrue(result.registry_path and result.registry_path.is_file())
            self.assertEqual(result.report["mode"], "shadow")
            self.assertIn("candidate_discovery", result.report)
            self.assertIn("profile", result.report["embedding"])
            self.assertIn("name", result.report["embedding"])
            self.assertIsNone(result.schema_candidates_path)
            self.assertTrue(result.review_queue_path.is_file())
            self.assertTrue(result.structure_audit_path.is_file())
            self.assertTrue(result.schema_observations_path.is_file())
            self.assertTrue(result.schema_sidecar_request_path.is_file())
            self.assertFalse((root / "constraints" / "schema_candidates.json").exists())
            self.assertFalse(
                result.report["schema_sidecar"]["executed_in_main_pipeline"]
            )

            with patch(
                "kg_constraints.pipeline.detect_final_communities",
                side_effect=RuntimeError("Leiden audit failed"),
            ):
                resilient = run_constraint_pipeline(
                    run_root=run_root,
                    structured_path=structured_path,
                    baseline_cross_bundle_path=baseline_path,
                    output_dir=root / "constraints-leiden-failure",
                    config=ConstraintConfig(
                        constraint_mode="enforce",
                        schema_discovery_mode="local",
                        approved_schema_path=str(
                            METHODS
                            / "kg_constraints"
                            / "approved_schema_extensions.yaml"
                        ),
                        embedding_cache_path=str(root / "embedding.sqlite3"),
                        decision_cache_path=str(root / "decisions.sqlite3"),
                    ),
                    llm_settings={
                        "model": "fake",
                        "embedding_model": "fake-embedding",
                        "timeout": 1,
                    },
                    embedding_provider=lambda texts: [
                        [1.0, float(index)] for index, _ in enumerate(texts)
                    ],
                )
            self.assertIn(
                "Leiden audit failed",
                resilient.report["community"]["final"]["dependency_error"],
            )

            with patch(
                "kg_constraints.pipeline.load_profile_embeddings",
                side_effect=RuntimeError("profile channel unavailable"),
            ):
                degraded = run_constraint_pipeline(
                    run_root=run_root,
                    structured_path=structured_path,
                    baseline_cross_bundle_path=baseline_path,
                    output_dir=root / "constraints-degraded",
                    config=ConstraintConfig(
                        constraint_mode="shadow",
                        schema_discovery_mode="local",
                        approved_schema_path=str(
                            METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
                        ),
                        embedding_cache_path=str(root / "embedding.sqlite3"),
                        decision_cache_path=str(root / "decisions.sqlite3"),
                    ),
                    llm_settings={
                        "model": "fake",
                        "embedding_model": "fake-embedding",
                        "timeout": 1,
                    },
                    embedding_provider=lambda texts: [
                        [1.0, float(index)] for index, _ in enumerate(texts)
                    ],
                )
            self.assertIn(
                "profile channel unavailable",
                degraded.report["embedding"]["profile"]["error"],
            )
            self.assertEqual(degraded.report["embedding"]["name"]["error"], "")

            with patch(
                "kg_constraints.pipeline.load_name_embeddings",
                side_effect=RuntimeError("name channel unavailable"),
            ):
                name_degraded = run_constraint_pipeline(
                    run_root=run_root,
                    structured_path=structured_path,
                    baseline_cross_bundle_path=baseline_path,
                    output_dir=root / "constraints-name-degraded",
                    config=ConstraintConfig(
                        constraint_mode="shadow",
                        schema_discovery_mode="local",
                        approved_schema_path=str(
                            METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
                        ),
                        embedding_cache_path=str(root / "embedding.sqlite3"),
                        decision_cache_path=str(root / "decisions.sqlite3"),
                    ),
                    llm_settings={
                        "model": "fake",
                        "embedding_model": "fake-embedding",
                        "timeout": 1,
                    },
                    embedding_provider=lambda texts: [
                        [1.0, float(index)] for index, _ in enumerate(texts)
                    ],
                )
            self.assertIn(
                "name channel unavailable",
                name_degraded.report["embedding"]["name"]["error"],
            )
            self.assertEqual(
                name_degraded.report["embedding"]["profile"]["error"], ""
            )

            with patch(
                "kg_constraints.pipeline.load_name_embeddings",
                side_effect=RuntimeError("name channel unavailable"),
            ):
                with self.assertRaisesRegex(RuntimeError, "name channel unavailable"):
                    run_constraint_pipeline(
                        run_root=run_root,
                        structured_path=structured_path,
                        baseline_cross_bundle_path=baseline_path,
                        output_dir=root / "constraints-enforce-failure",
                        config=ConstraintConfig(
                            constraint_mode="enforce",
                            schema_discovery_mode="local",
                            approved_schema_path=str(
                                METHODS
                                / "kg_constraints"
                                / "approved_schema_extensions.yaml"
                            ),
                            embedding_cache_path=str(root / "embedding.sqlite3"),
                            decision_cache_path=str(root / "decisions.sqlite3"),
                        ),
                        llm_settings={
                            "model": "fake",
                            "embedding_model": "fake-embedding",
                            "timeout": 1,
                        },
                    )

            with patch("kg_constraints.pipeline.load_name_embeddings") as disabled_loader:
                disabled = run_constraint_pipeline(
                    run_root=run_root,
                    structured_path=structured_path,
                    baseline_cross_bundle_path=baseline_path,
                    output_dir=root / "constraints-name-disabled",
                    config=ConstraintConfig(
                        constraint_mode="shadow",
                        schema_discovery_mode="local",
                        name_embedding_enabled=False,
                        approved_schema_path=str(
                            METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
                        ),
                        embedding_cache_path=str(root / "embedding.sqlite3"),
                        decision_cache_path=str(root / "decisions.sqlite3"),
                    ),
                    llm_settings={
                        "model": "fake",
                        "embedding_model": "fake-embedding",
                        "timeout": 1,
                    },
                    embedding_provider=lambda texts: [
                        [1.0, float(index)] for index, _ in enumerate(texts)
                    ],
                )
            disabled_loader.assert_not_called()
            self.assertFalse(
                disabled.report["candidate_discovery"]["name_embedding_enabled"]
            )

    def test_shadow_builds_complete_constrained_preview_without_network_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_root = root / "runs"
            theme = run_root / "theme-a"
            methods = theme / "methods_run"
            methods.mkdir(parents=True)
            (theme / "theme_meta.json").write_text(
                json.dumps({"top_theme": "Theme A"}), encoding="utf-8"
            )
            progress = synthetic_progress()
            progress["all_structured_relationships"] = progress[
                "all_structured_relationships"
            ][:1]
            progress["all_relationships"] = ["Alpha uses Beta."]
            (methods / "progress.json").write_text(
                json.dumps(progress), encoding="utf-8"
            )

            record = {
                "paper_id": "p1",
                "year": 2026,
                "title": "Alpha uses Beta",
                "abstract": "Alpha uses Beta in our architecture.",
                "top_theme": "Theme A",
                "research_field": "Testing",
                "method_family": "Alpha family",
                "method_design": "Alpha design",
                "taxonomy_path": ["Theme A", "Testing"],
            }
            structured_path = root / "structured.json"
            structured_path.write_text(json.dumps([record]), encoding="utf-8")
            academic_bundle_path = root / "academic.json"
            academic_bundle_path.write_text(
                json.dumps(
                    {
                        "meta": {"paper_count": 1},
                        "taxonomy_tree": {"children": []},
                        "graph": {"nodes": [], "edges": []},
                        "method_graph": {"nodes": [], "edges": []},
                    }
                ),
                encoding="utf-8",
            )
            taxonomy_path = root / "taxonomy.json"
            taxonomy_path.write_text(
                json.dumps({"children": []}), encoding="utf-8"
            )
            baseline_cross_path = root / "baseline-cross.json"
            baseline_cross_path.write_text(
                json.dumps(
                    {
                        "meta": {},
                        "papers": [{"paper_id": "p1", "title": record["title"]}],
                        "entities": [
                            {
                                "id": "entity:alpha",
                                "name": "Alpha",
                                "type": "Model",
                                "paper_ids": ["p1"],
                                "relation_count": 1,
                            },
                            {
                                "id": "entity:beta",
                                "name": "Beta",
                                "type": "Method",
                                "paper_ids": ["p1"],
                                "relation_count": 1,
                            },
                        ],
                        "relationships": [],
                        "graph": {"nodes": [], "edges": []},
                        "synonym_map": {},
                        "quality_report": {},
                    }
                ),
                encoding="utf-8",
            )
            official_output = root / "outputs" / "unified.json"
            config = ConstraintConfig(
                constraint_mode="shadow",
                schema_discovery_mode="local",
                approved_schema_path=str(
                    METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
                ),
                embedding_cache_path=str(root / "embedding.sqlite3"),
                decision_cache_path=str(root / "decisions.sqlite3"),
            )

            with patch(
                "kg_constraints.pipeline.load_profile_embeddings",
                return_value=(
                    {
                        hashlib.sha256(b"Model\0alpha").hexdigest(): [1.0, 0.0],
                        hashlib.sha256(b"Method\0beta").hexdigest(): [0.0, 1.0],
                    },
                    {"profiles": 2, "cache_hits": 0, "embedded": 2, "batches": 1},
                ),
            ) as embedding_loader, patch(
                "kg_constraints.pipeline.load_name_embeddings",
                return_value=(
                    {
                        hashlib.sha256(b"Model\0alpha").hexdigest(): [1.0, 0.0],
                        hashlib.sha256(b"Method\0beta").hexdigest(): [0.0, 1.0],
                    },
                    {
                        "profiles": 2,
                        "unique_names": 2,
                        "cache_hits": 0,
                        "runtime_reuses": 0,
                        "embedded": 2,
                        "batches": 1,
                    },
                ),
            ) as name_embedding_loader:
                result = run_constraint_outputs(
                    run_root=run_root,
                    structured_path=structured_path,
                    academic_bundle_path=academic_bundle_path,
                    baseline_cross_bundle_path=baseline_cross_path,
                    baseline_theme_bundles=[],
                    output_path=official_output,
                    llm_settings={"model": "fake", "embedding_model": "fake"},
                    constraint_config=config,
                    metrics=None,
                )

            embedding_loader.assert_called_once()
            name_embedding_loader.assert_called_once()
            candidate_path = (
                official_output.parent
                / "constraints"
                / "candidate_unified_bundle.json"
            )
            baseline_preview_path = (
                official_output.parent
                / "constraints"
                / "baseline_unified_bundle.json"
            )
            self.assertTrue(baseline_preview_path.is_file())
            self.assertTrue(candidate_path.is_file())
            self.assertTrue(
                (
                    official_output.parent
                    / "constraints"
                    / "_baseline"
                    / "unified_academic_map_bundle.json"
                ).is_file()
            )
            self.assertTrue(
                (
                    official_output.parent
                    / "constraints"
                    / "_candidate"
                    / "unified_academic_map_bundle.json"
                ).is_file()
            )
            candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
            self.assertEqual(len(candidate["papers"]), 1)
            self.assertEqual(len(candidate["entities"]), 2)
            self.assertEqual(len(candidate["relationships"]), 1)
            self.assertEqual(set(candidate["theme_bundles"]), {"Theme A"})
            self.assertTrue(candidate["relationships"][0]["source_id"])
            self.assertTrue(candidate["relationships"][0]["target_id"])
            self.assertEqual(result.mode, "shadow")
            validate_pipeline_outputs(
                candidate_path,
                structured_path,
                taxonomy_path,
            )

    def test_off_pipeline_is_a_true_bypass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            baseline = root / "baseline.json"
            baseline.write_text("{}", encoding="utf-8")
            with patch("kg_constraints.pipeline.load_name_embeddings") as name_loader, patch(
                "kg_constraints.pipeline.load_profile_embeddings"
            ) as profile_loader:
                result = run_constraint_pipeline(
                    run_root=root / "missing-runs",
                    structured_path=root / "missing-structured.json",
                    baseline_cross_bundle_path=baseline,
                    output_dir=root / "constraints",
                    config=ConstraintConfig(
                        constraint_mode="off",
                        schema_discovery_mode="off",
                    ),
                    llm_settings={},
                )
            name_loader.assert_not_called()
            profile_loader.assert_not_called()
            self.assertEqual(result.candidate_cross_bundle_path, baseline)
            self.assertFalse((root / "constraints").exists())

    def test_off_wrapper_removes_stale_previews_but_keeps_registry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            outputs = root / "outputs"
            constraints = outputs / "constraints"
            constraints.mkdir(parents=True)
            for name in (
                "constraint_report.json",
                "schema_candidates.json",
                "candidate_cross_bundle.json",
                "baseline_unified_bundle.json",
                "candidate_unified_bundle.json",
                "progress.constrained.json",
            ):
                (constraints / name).write_text("{}", encoding="utf-8")
            registry = constraints / "canonical_registry.sqlite3"
            registry.write_bytes(b"preserved-registry")
            baseline = root / "baseline.json"
            baseline.write_text("{}", encoding="utf-8")

            result = run_constraint_outputs(
                run_root=root / "missing-runs",
                structured_path=root / "missing-structured.json",
                academic_bundle_path=root / "missing-academic.json",
                baseline_cross_bundle_path=baseline,
                baseline_theme_bundles=[],
                output_path=outputs / "unified.json",
                llm_settings={},
                constraint_config=ConstraintConfig(
                    constraint_mode="off",
                    schema_discovery_mode="off",
                ),
                metrics=None,
            )

            self.assertEqual(result.mode, "off")
            self.assertEqual(registry.read_bytes(), b"preserved-registry")
            self.assertEqual(
                sorted(path.name for path in constraints.iterdir()),
                ["canonical_registry.sqlite3"],
            )

    def test_enforce_requires_leiden_dependencies(self):
        item = profile("a", "Alpha")
        with patch(
            "kg_constraints.community._load_leiden",
            side_effect=LeidenUnavailable("missing Leiden"),
        ):
            with self.assertRaises(LeidenUnavailable):
                detect_profile_communities(
                    [item], [], seed=42, mode="enforce"
                )

    def test_autoschema_does_not_modify_ontology(self):
        config = ConstraintConfig(
            constraint_mode="shadow",
            schema_discovery_mode="local",
            relation_candidate_min_papers=2,
            approved_schema_path=str(
                METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
            ),
        )
        quarantine = [
            {
                "failed_rules": ["unknown_relation"],
                "original_relation": "calibrates",
                "source_type": "Method",
                "target_type": "Model",
                "paper_id": paper_id,
                "evidence": "evidence",
            }
            for paper_id in ("p1", "p2")
        ]
        result = discover_schema_candidates(
            quarantine=quarantine,
            relationships=[],
            profiles=[],
            config=config,
            llm_settings={},
        )
        self.assertEqual(result["qualified_count"], 1)
        self.assertFalse(result["ontology_modified"])
        self.assertTrue(result["approval_file_required"])


if __name__ == "__main__":
    unittest.main()
