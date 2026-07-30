from __future__ import annotations

import importlib
import json
import logging
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(METHODS))

from academicmap_pipeline.bundle_stage import build_unified_bundle
from academicmap_pipeline.theme_stage import (
    _existing_paper_runs,
    _existing_progress_matches,
)
from entity_resolution.candidates import discover_incremental_topk_candidates
from entity_resolution.community_routing import build_community_routes
from entity_resolution.profiles import EntityProfile
from kg_constraints.canonicalization import CanonicalizationResult
from kg_constraints.community import CommunityResult
from kg_constraints.config import ConstraintConfig
from kg_constraints.pipeline import run_constraint_pipeline
from kg_constraints.registry import CanonicalRegistry
from kg_constraints.validation import merge_progress_payloads
from methods_relationship_code_2.synonyms.candidates import build_similarity_pairs


def make_profile(
    key: str,
    name: str,
    entity_type: str = "Method",
    paper_ids: set[str] | None = None,
) -> EntityProfile:
    return EntityProfile(
        key=key,
        name=name,
        entity_type=entity_type,
        aliases={name},
        paper_ids=set(paper_ids or {"p1"}),
        contexts=[f"Context for {name}."],
        mention_count=1,
    )


def singleton_result(profile: EntityProfile) -> CanonicalizationResult:
    return CanonicalizationResult(
        canonical_by_profile={profile.key: profile.key},
        groups={profile.key: [profile.key]},
        alias_map={},
        decisions=[],
        ambiguous_clusters=[],
        cache_hits=0,
        llm_failures=0,
    )


def progress(entries: list[dict], relationships: list[dict]) -> dict:
    return {
        "completed_indices": list(range(1, len(entries) + 1)),
        "all_keywords": {
            str(index): item for index, item in enumerate(entries, start=1)
        },
        "all_relationships": [item["statement"] for item in relationships],
        "all_structured_relationships": relationships,
        "rejected_relationships": [],
    }


class DeepSeek11IncrementalResolutionTests(unittest.TestCase):
    def test_baseline_similarity_pairs_must_touch_a_new_entity(self):
        pairs = build_similarity_pairs(
            {
                "Old A": [1.0, 0.0],
                "Old B": [0.9, 0.1],
                "New C": [0.8, 0.2],
            },
            auto_same_threshold=0.85,
            llm_threshold=0.60,
            query_terms={"New C"},
        )
        names = {
            tuple(sorted((item["term_a"], item["term_b"]))) for item in pairs
        }
        self.assertNotIn(("Old A", "Old B"), names)
        self.assertTrue(all("New C" in pair for pair in names))

    def test_existing_extraction_is_found_by_paper_id_not_current_slot(self):
        with tempfile.TemporaryDirectory() as temp:
            output_root = Path(temp) / "methods_run"
            progress_path = output_root / "7" / "progress.json"
            progress_path.parent.mkdir(parents=True)
            progress_path.write_text(
                json.dumps(
                    {
                        "all_keywords": {
                            "1": {
                                "academic_paper_id": "paper-stable-id",
                                "title": "Stable paper",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                _existing_paper_runs(output_root), {"paper-stable-id": 7}
            )
            self.assertTrue(
                _existing_progress_matches(
                    progress_path,
                    99,
                    "paper-stable-id",
                    "Stable paper",
                )
            )

    def test_baseline_increment_appends_without_rewriting_old_synonym_map(self):
        loaded_before = set(sys.modules)
        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAI = object
        with patch.dict(sys.modules, {"openai": fake_openai}):
            synonym_pipeline = importlib.import_module(
                "methods_relationship_code_2.synonyms.pipeline"
            )

        def cleanup_imports() -> None:
            names = (
                "methods_relationship_code_2.synonyms.pipeline",
                "methods_relationship_code_2.synonyms.detector",
                "methods_relationship_code_2.synonyms.decisions",
            )
            for name in names:
                if name not in loaded_before:
                    sys.modules.pop(name, None)
            package = sys.modules.get("methods_relationship_code_2.synonyms")
            if package is not None and "methods_relationship_code_2.synonyms.pipeline" not in loaded_before:
                package.__dict__.pop("pipeline", None)

        self.addCleanup(cleanup_imports)
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp)
            progress_path = run_dir / "progress.json"
            payload = {
                "all_keywords": {
                    "1": {
                        "title": "Old and new",
                        "keywords": ["Old Alias", "Old Canonical", "New Alias"],
                        "ontology": {
                            "Old Alias": "Method",
                            "Old Canonical": "Method",
                            "New Alias": "Method",
                        },
                    }
                },
                "all_relationships": ["New Alias uses Old Canonical."],
            }
            progress_path.write_text(json.dumps(payload), encoding="utf-8")
            synonym_pipeline.configure_run_outputs(run_dir, progress_path)
            with patch.object(
                synonym_pipeline,
                "_collect_entities_by_type",
                return_value=(
                    {"Method": ["Old Alias", "Old Canonical", "New Alias"]},
                    {
                        "Old Alias": "Method",
                        "Old Canonical": "Method",
                        "New Alias": "Method",
                    },
                ),
            ), patch.object(
                synonym_pipeline,
                "_build_surface_synonym_map",
                return_value={},
            ), patch.object(
                synonym_pipeline,
                "_build_synonym_map",
                return_value={
                    "Old Alias": "New Alias",
                    "New Alias": "Old Canonical",
                },
            ):
                synonym_pipeline.step2_synonym_replace(
                    object(),
                    payload,
                    query_entities={"New Alias"},
                    existing_synonym_map={"Old Alias": "Old Canonical"},
                )
            saved = json.loads(
                (run_dir / "synonym_map.json").read_text(encoding="utf-8")
            )
            for handler in list(synonym_pipeline.logger.handlers):
                if isinstance(handler, logging.FileHandler):
                    synonym_pipeline.logger.removeHandler(handler)
                    handler.close()
        self.assertEqual(saved["Old Alias"], "Old Canonical")
        self.assertEqual(saved["New Alias"], "Old Canonical")
        _, type_map = synonym_pipeline._collect_entities_by_type(
            {
                "all_keywords": {
                    "1": {
                        "keywords": ["Old Alias"],
                        "ontology": {"Old Alias": "Object"},
                    },
                    "2": {
                        "keywords": ["Old Alias", "New Alias"],
                        "ontology": {
                            "Old Alias": "Method",
                            "New Alias": "Method",
                        },
                    },
                }
            },
            object(),
            query_entities={"New Alias"},
            existing_entity_type_map={"Old Alias": "Model"},
        )
        self.assertEqual(type_map["Old Alias"], "Model")

    def test_incremental_topk_keeps_reverse_candidates_and_excludes_old_old(self):
        old_a = make_profile("old-a", "Old A")
        old_b = make_profile("old-b", "Old B")
        new_a = make_profile("new-a", "New A", paper_ids={"p2"})
        new_b = make_profile("new-b", "New B", paper_ids={"p2"})
        profiles = [old_a, old_b, new_a, new_b]
        vectors = {
            old_a.key: [1.0, 0.0],
            old_b.key: [0.0, 1.0],
            new_a.key: [0.8, 0.6],
            new_b.key: [0.7, 0.7],
        }
        previous = {
            "name": {},
            "profile": {
                old_a.key: [{"key": old_b.key, "score": 0.0}],
                old_b.key: [{"key": old_a.key, "score": 0.0}],
            },
        }
        clusters, _, index = discover_incremental_topk_candidates(
            profiles,
            vectors,
            {},
            query_keys={new_a.key, new_b.key},
            name_top_k=2,
            profile_top_k=2,
            name_min_similarity=0.0,
            profile_min_similarity=0.0,
            previous_index=previous,
        )
        pairs = {tuple(sorted(cluster.member_keys)) for cluster in clusters}
        self.assertNotIn(tuple(sorted((old_a.key, old_b.key))), pairs)
        self.assertIn(tuple(sorted((old_a.key, new_a.key))), pairs)
        reverse_keys = {
            item["key"] for item in index["profile"].get(old_a.key, [])
        }
        self.assertTrue(reverse_keys & {new_a.key, new_b.key})

    def test_community_route_uses_distinct_registry_anchors(self):
        query = make_profile("query", "New Method", paper_ids={"p2"})
        anchor = make_profile("anchor", "Anchor Model", "Model")
        old_method = make_profile("old", "Old Method")
        routes, report = build_community_routes(
            [query, anchor, old_method],
            {
                "all_structured_relationships": [
                    {
                        "source": "Anchor Model",
                        "source_type": "Model",
                        "relation": "uses",
                        "target": "New Method",
                        "target_type": "Method",
                    }
                ]
            },
            query_keys={query.key},
            identity_info={
                anchor.key: {"canonical_id": "entity:anchor", "source": "canonical"},
                old_method.key: {"canonical_id": "entity:old", "source": "canonical"},
            },
            membership={"entity:anchor": "community-1", "entity:old": "community-1"},
            top_n=2,
        )
        self.assertEqual(report["community_routed_count"], 1)
        self.assertEqual(report["routes"][0]["selected_communities"], ["community-1"])
        self.assertIn(old_method.key, routes[query.key])

    def test_community_route_without_anchor_requires_global_fallback(self):
        query = make_profile("query", "Unanchored Method", paper_ids={"p2"})
        routes, report = build_community_routes(
            [query],
            {"all_structured_relationships": []},
            query_keys={query.key},
            identity_info={},
            membership={},
            top_n=2,
        )
        self.assertEqual(report["global_required_count"], 1)
        self.assertEqual(report["routes"][0]["selected_communities"], [])
        self.assertEqual(routes[query.key], set())

    def test_progress_merge_uses_paper_id_instead_of_slot(self):
        base = progress(
            [
                {
                    "academic_paper_id": "p1",
                    "title": "Old",
                    "keywords": ["Old"],
                    "ontology": {"Old": "Method"},
                }
            ],
            [],
        )
        delta = progress(
            [
                {
                    "academic_paper_id": "p2",
                    "title": "New",
                    "keywords": ["New"],
                    "ontology": {"New": "Method"},
                }
            ],
            [],
        )
        delta["all_keywords"] = {"99": delta["all_keywords"].pop("1")}
        merged = merge_progress_payloads(base, delta)
        self.assertEqual(
            [
                item["academic_paper_id"]
                for item in merged["all_keywords"].values()
            ],
            ["p1", "p2"],
        )
        self.assertEqual(list(merged["all_keywords"]), ["1", "2"])

    def test_registry_incremental_does_not_deactivate_old_entities(self):
        old = make_profile("old", "Old Method")
        new = make_profile("new", "New Method", paper_ids={"p2"})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "registry.sqlite3"
            with CanonicalRegistry(path) as registry:
                registry.register(
                    [old],
                    singleton_result(old),
                    baseline_entities=[],
                    schema_version="schema",
                    algorithm_version="v1",
                    model="fake",
                    release_id="r1",
                )
                registry.register_incremental(
                    [new],
                    singleton_result(new),
                    baseline_entities=[],
                    schema_version="schema",
                    algorithm_version="v1",
                    model="fake",
                    release_id="r2",
                )
                self.assertIn(old.key, registry.profile_identity_info([old]))
            connection = sqlite3.connect(path)
            try:
                statuses = dict(
                    connection.execute(
                        "SELECT canonical_name, status FROM entities"
                    ).fetchall()
                )
            finally:
                connection.close()
        self.assertEqual(statuses["Old Method"], "active")
        self.assertEqual(statuses["New Method"], "active")

    def test_unified_bundle_prefers_paper_id_for_taxonomy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            academic = root / "academic.json"
            structured = root / "structured.json"
            cross = root / "cross.json"
            output = root / "unified.json"
            academic.write_text(
                json.dumps({"meta": {}, "taxonomy_tree": {}, "graph": {}, "method_graph": {}}),
                encoding="utf-8",
            )
            structured.write_text(
                json.dumps(
                    [
                        {
                            "paper_id": "p-new",
                            "title": "Correct title",
                            "top_theme": "Vision",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            cross.write_text(
                json.dumps(
                    {
                        "papers": [
                            {
                                "paper_id": "slot-99",
                                "academic_paper_id": "p-new",
                                "title": "A deliberately different title",
                            }
                        ],
                        "entities": [],
                        "relationships": [],
                        "rejected_relationships": [],
                        "synonym_map": {},
                        "graph": {"nodes": [], "edges": []},
                    }
                ),
                encoding="utf-8",
            )
            build_unified_bundle(academic, structured, cross, [], output)
            bundle = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(bundle["papers"][0]["paper_id"], "p-new")
        self.assertEqual(bundle["papers"][0]["taxonomy"]["top_theme"], "Vision")
        self.assertEqual(bundle["indexes"]["papers_by_top_theme"]["Vision"], ["p-new"])

    def test_candidate_increment_only_judges_new_entity_inside_community(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_root = root / "runs"
            theme = run_root / "theme-a"
            methods = theme / "methods_run"
            methods.mkdir(parents=True)
            (theme / "theme_meta.json").write_text(
                json.dumps({"top_theme": "Theme A"}), encoding="utf-8"
            )
            structured_path = root / "structured.json"
            baseline_path = root / "baseline.json"
            output_dir = root / "constraints"

            p1 = {
                "academic_paper_id": "p1",
                "title": "Anchor Model uses Legacy Method",
                "keywords": ["Anchor Model", "Legacy Method"],
                "ontology": {"Anchor Model": "Model", "Legacy Method": "Method"},
            }
            r1 = {
                "source": "Anchor Model",
                "source_type": "Model",
                "relation": "uses",
                "target": "Legacy Method",
                "target_type": "Method",
                "statement": "Anchor Model uses Legacy Method.",
                "evidence": "Anchor Model uses Legacy Method",
                "paper_id": "p1",
                "paper_ids": ["p1"],
            }
            (methods / "progress.json").write_text(
                json.dumps(progress([p1], [r1])), encoding="utf-8"
            )
            records = [
                {
                    "paper_id": "p1",
                    "title": p1["title"],
                    "abstract": "Anchor Model uses Legacy Method in the system.",
                    "top_theme": "Theme A",
                }
            ]
            structured_path.write_text(json.dumps(records), encoding="utf-8")

            def write_baseline(include_new: bool) -> None:
                papers = [{"paper_id": "p1", "title": p1["title"]}]
                entities = [
                    {"id": "entity:anchor", "name": "Anchor Model", "type": "Model"},
                    {"id": "entity:legacy", "name": "Legacy Method", "type": "Method"},
                ]
                if include_new:
                    papers.append({"paper_id": "p2", "title": "Anchor Model uses New Method"})
                    entities.append(
                        {"id": "entity:new", "name": "New Method", "type": "Method"}
                    )
                baseline_path.write_text(
                    json.dumps(
                        {
                            "papers": papers,
                            "entities": entities,
                            "relationships": [],
                            "synonym_map": {},
                            "quality_report": {},
                        }
                    ),
                    encoding="utf-8",
                )

            write_baseline(False)
            config = ConstraintConfig(
                constraint_mode="shadow",
                schema_discovery_mode="local",
                approved_schema_path=str(
                    METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
                ),
                embedding_cache_path=str(root / "embedding.sqlite3"),
                decision_cache_path=str(root / "decisions.sqlite3"),
            )

            def embed(texts: list[str]) -> list[list[float]]:
                vectors = []
                for text in texts:
                    first = str(text).splitlines()[0]
                    name = first.removeprefix("Name: ")
                    vectors.append(
                        [0.0, 1.0] if name == "Anchor Model" else [1.0, 0.0]
                    )
                return vectors

            def one_community(entities, *_args, **_kwargs):
                ids = sorted(str(entity.get("id") or "") for entity in entities)
                return CommunityResult(
                    membership={entity_id: "community-1" for entity_id in ids},
                    communities=[
                        {
                            "community_id": "community-1",
                            "members": ids,
                            "size": len(ids),
                        }
                    ],
                )

            llm_settings = {
                "model": "fake",
                "embedding_model": "fake-embedding",
                "timeout": 1,
                "pair_concurrency_min": 1,
                "pair_concurrency_max": 1,
            }
            calls: list[tuple[str, str]] = []

            def decide(left: EntityProfile, right: EntityProfile) -> str:
                calls.append(tuple(sorted((left.name, right.name))))
                return "SAME"

            with patch(
                "kg_constraints.pipeline.detect_final_communities",
                side_effect=one_community,
            ):
                run_constraint_pipeline(
                    run_root=run_root,
                    structured_path=structured_path,
                    baseline_cross_bundle_path=baseline_path,
                    output_dir=output_dir,
                    config=config,
                    llm_settings=llm_settings,
                    embedding_provider=embed,
                    name_embedding_provider=embed,
                    decision_provider=decide,
                )

                p2 = {
                    "academic_paper_id": "p2",
                    "title": "Anchor Model uses New Method",
                    "keywords": ["Anchor Model", "New Method"],
                    "ontology": {"Anchor Model": "Model", "New Method": "Method"},
                }
                r2 = {
                    "source": "Anchor Model",
                    "source_type": "Model",
                    "relation": "uses",
                    "target": "New Method",
                    "target_type": "Method",
                    "statement": "Anchor Model uses New Method.",
                    "evidence": "Anchor Model uses New Method",
                    "paper_id": "p2",
                    "paper_ids": ["p2"],
                }
                (methods / "progress.json").write_text(
                    json.dumps(progress([p1, p2], [r1, r2])), encoding="utf-8"
                )
                records.append(
                    {
                        "paper_id": "p2",
                        "title": p2["title"],
                        "abstract": "Anchor Model uses New Method in the system.",
                        "top_theme": "Theme A",
                    }
                )
                structured_path.write_text(json.dumps(records), encoding="utf-8")
                write_baseline(True)
                result = run_constraint_pipeline(
                    run_root=run_root,
                    structured_path=structured_path,
                    baseline_cross_bundle_path=baseline_path,
                    output_dir=output_dir,
                    config=config,
                    llm_settings=llm_settings,
                    embedding_provider=embed,
                    name_embedding_provider=embed,
                    decision_provider=decide,
                    new_paper_ids={"p2"},
                    affected_themes={"Theme A"},
                )

            self.assertTrue(result.report["incremental"]["executed"])
            self.assertEqual(result.report["incremental"]["old_relationship_rechecked_count"], 0)
            self.assertEqual(result.report["candidate_discovery"]["old_old_candidate_count"], 0)
            self.assertEqual(result.report["candidate_discovery"]["global_fallback_count"], 0)
            self.assertEqual(calls, [("Legacy Method", "New Method")])
            self.assertEqual(
                result.report["candidate_discovery"]["exact_registry_identity_count"], 1
            )
            candidate = json.loads(
                result.candidate_cross_bundle_path.read_text(encoding="utf-8")
            )
            legacy = next(
                entity for entity in candidate["entities"] if entity["id"] == "entity:legacy"
            )
            self.assertEqual(legacy["paper_ids"], ["p1"])
            self.assertEqual(result.report["review_queue"]["count"], 1)
            self.assertIn(
                result.report["review_queue"]["items"][0]["reason"],
                {"llm_same_requires_review", "name_similarity_below_threshold"},
            )
            delta = json.loads(
                (output_dir / "incremental_delta_progress.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                [item["academic_paper_id"] for item in delta["all_keywords"].values()],
                ["p2"],
            )


if __name__ == "__main__":
    unittest.main()
