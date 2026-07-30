from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(METHODS))

from kg_constraints.bundle import build_constraint_bundle
from kg_constraints.candidates import CandidateCluster, discover_topk_candidates
from kg_constraints.canonicalization import CanonicalizationResult, canonicalize_profiles
from kg_constraints.community import CommunityResult
from kg_constraints.config import load_constraint_config
from kg_constraints.entity_rules import resolve_with_rules
from kg_constraints.pipeline import (
    _baseline_resolution_context,
    _registry_resolution_context,
)
from kg_constraints.profiles import EntityProfile
from kg_constraints.registry import CanonicalRegistry, RegisteredEntity, RegistryResult
from kg_constraints.relation_normalization import review_ambiguous_relations
from kg_constraints.schema import load_schema_catalog
from kg_constraints.validation import locate_evidence_parts
from schema_evolution import main as schema_evolution_main


def make_profile(
    key: str,
    name: str,
    entity_type: str = "Method",
    *,
    papers: set[str] | None = None,
    contexts: list[str] | None = None,
    aliases: set[str] | None = None,
) -> EntityProfile:
    return EntityProfile(
        key=key,
        name=name,
        entity_type=entity_type,
        aliases=set(aliases or {name}),
        paper_ids=set(papers or {"p1"}),
        contexts=list(contexts or [f"Context for {name}"]),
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


class DeepSeek9PostExtractionTests(unittest.TestCase):
    def test_all_ablation_configs_load(self):
        config_dir = METHODS / "kg_constraints" / "ablation"
        expected = {
            "b1_only.yaml": "off",
            "b1_rules.yaml": "rules",
            "full_postcheck.yaml": "rules_llm",
        }
        for filename, resolution_mode in expected.items():
            config = load_constraint_config(config_dir / filename)
            self.assertEqual(config.candidate_strategy, "topk")
            self.assertEqual(config.entity_resolution_mode, resolution_mode)

    def test_evidence_locations_point_back_to_original_fields(self):
        record = {
            "title": "Alpha Method: a study",
            "abstract": "We use Beta-Model. Alpha Method improves it.",
        }
        locations, exact = locate_evidence_parts(
            record, ["Beta Model", "Alpha Method improves it"]
        )
        self.assertEqual([item["field"] for item in locations], ["abstract", "abstract"])
        self.assertEqual(exact, ["Beta-Model", "Alpha Method improves it"])
        for location, expected in zip(locations, exact):
            source = record[location["field"]]
            self.assertEqual(
                source[location["start_char"] : location["end_char"]], expected
            )

    def test_approved_relation_alias_does_not_call_llm(self):
        schema = load_schema_catalog(
            METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
        )
        item = {
            "theme": "Theme",
            "paper_id": "p1",
            "source": "Alpha Method",
            "source_type": "Method",
            "original_relation": "utilises",
            "relation": "utilises",
            "target": "Beta Model",
            "target_type": "Model",
            "evidence": "Alpha Method utilises Beta Model.",
            "evidence_text": "Alpha Method utilises Beta Model.",
            "evidence_locations": [
                {
                    "field": "abstract",
                    "sentence_index": 0,
                    "start_char": 0,
                    "end_char": 34,
                    "text": "Alpha Method utilises Beta Model.",
                }
            ],
            "failed_rules": ["unknown_relation"],
            "original": {"evidence": "Alpha Method utilises Beta Model."},
        }
        with tempfile.TemporaryDirectory() as temp:
            result = review_ambiguous_relations(
                {"all_structured_relationships": [], "all_relationships": []},
                [item],
                schema=schema,
                cache_path=Path(temp) / "decisions.sqlite3",
                candidate_limit=5,
                model="fake",
                schema_version=schema.version,
                algorithm_version="v9",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                provider=lambda *_: (_ for _ in ()).throw(
                    AssertionError("LLM must not be called for an approved alias")
                ),
                aliases_path=METHODS / "kg_constraints" / "relation_aliases.yaml",
            )
        self.assertEqual(result.alias_mapped, 1)
        self.assertEqual(result.recovered[0]["canonical_relation"], "uses")
        self.assertEqual(result.decisions[0]["decision_source"], "relation_alias")

    def test_topk_is_type_isolated_deduplicated_and_stable(self):
        profiles = [
            make_profile("a", "Alpha Method"),
            make_profile("b", "Alpha Technique"),
            make_profile("c", "Alpha Model", "Model"),
        ]
        vectors = {
            "a": [1.0, 0.0],
            "b": [0.99, 0.01],
            "c": [1.0, 0.0],
        }
        first, report = discover_topk_candidates(
            profiles,
            vectors,
            vectors,
            name_top_k=5,
            profile_top_k=5,
            name_min_similarity=0.60,
            profile_min_similarity=0.60,
        )
        second, _ = discover_topk_candidates(
            profiles,
            vectors,
            vectors,
            name_top_k=5,
            profile_top_k=5,
            name_min_similarity=0.60,
            profile_min_similarity=0.60,
        )
        self.assertEqual([item.member_keys for item in first], [("a", "b")])
        self.assertEqual([item.as_dict({p.key: p for p in profiles}) for item in first],
                         [item.as_dict({p.key: p for p in profiles}) for item in second])
        self.assertEqual(report["candidate_pair_count"], 1)

    def test_rules_block_versions_and_leave_semantic_modifiers_for_edc(self):
        version = resolve_with_rules(
            make_profile("a", "SAM2"),
            make_profile("b", "SAM3"),
            approved_decisions={},
        )
        modifier = resolve_with_rules(
            make_profile("c", "Transformer"),
            make_profile("d", "Vision Transformer"),
            approved_decisions={},
        )
        self.assertIsNotNone(version)
        self.assertEqual(version.label, "DIFFERENT")
        self.assertEqual(version.source, "version_or_dimension_conflict")
        self.assertIsNone(modifier)

    def test_rule_resolved_plural_avoids_edc_request(self):
        profiles = [
            make_profile("a", "Graph Model", papers={"p1"}),
            make_profile("b", "Graph Models", papers={"p1"}),
        ]
        cluster = CandidateCluster(
            "pair", "Method", ("a", "b"), 0.99, "name_topk", False
        )
        with tempfile.TemporaryDirectory() as temp:
            result = canonicalize_profiles(
                profiles,
                [cluster],
                existing_canonical_names=set(),
                cache_path=Path(temp) / "decisions.sqlite3",
                model="fake",
                schema_version="schema",
                algorithm_version="v9",
                base_url="",
                api_key="",
                request_timeout=1,
                max_retries=1,
                retry_base_delay=0,
                retry_max_delay=0,
                decision_provider=lambda *_: (_ for _ in ()).throw(
                    AssertionError("EDC must not run for a deterministic plural rule")
                ),
            )
        self.assertEqual(result.llm_request_count, 0)
        self.assertEqual(result.rule_resolved_count, 1)
        self.assertEqual(result.decisions[0]["source"], "same_paper_regular_plural")

    def test_deepseek6_synonyms_are_forced_back_into_review(self):
        profiles = [
            make_profile("long", "Large Language Model", "Model"),
            make_profile("short", "LLM", "Model"),
        ]
        forced, _ = _baseline_resolution_context(
            profiles,
            {"synonym_map": {"LLM": "Large Language Model"}, "entities": []},
        )
        self.assertEqual(
            forced[("long", "short")], "baseline_synonym_recheck"
        )

    def test_split_registry_alias_does_not_keep_the_same_stable_id(self):
        with tempfile.TemporaryDirectory() as temp:
            registry_path = Path(temp) / "registry.sqlite3"
            original = make_profile(
                "long",
                "Large Language Model",
                "Model",
                aliases={"Large Language Model", "LLM"},
            )
            with CanonicalRegistry(registry_path) as registry:
                first = registry.register(
                    [original],
                    singleton_result(original),
                    baseline_entities=[],
                    schema_version="schema",
                    algorithm_version="v8",
                    model="fake",
                    release_id="r1",
                )
                original_id = first.entities[0].canonical_id

            profiles = [
                make_profile("long", "Large Language Model", "Model"),
                make_profile("short", "LLM", "Model"),
            ]
            separated = CanonicalizationResult(
                canonical_by_profile={"long": "long", "short": "short"},
                groups={"long": ["long"], "short": ["short"]},
                alias_map={},
                decisions=[],
                ambiguous_clusters=[],
                cache_hits=0,
                llm_failures=0,
            )
            with CanonicalRegistry(registry_path) as registry:
                identity = registry.profile_identity_info(profiles)
                _, _, preferred = _registry_resolution_context(profiles, identity)
                second = registry.register(
                    profiles,
                    separated,
                    baseline_entities=[],
                    schema_version="schema",
                    algorithm_version="v9",
                    model="fake",
                    release_id="r2",
                    preferred_existing_ids=preferred,
                )
        ids = {item.canonical_name: item.canonical_id for item in second.entities}
        self.assertEqual(ids["Large Language Model"], original_id)
        self.assertNotEqual(ids["LLM"], original_id)

    def test_post_merge_validation_quarantines_missing_evidence_location(self):
        source = make_profile("source", "Alpha", "Model")
        target = make_profile("target", "Beta", "Method")
        canonicalization = CanonicalizationResult(
            canonical_by_profile={"source": "source", "target": "target"},
            groups={"source": ["source"], "target": ["target"]},
            alias_map={},
            decisions=[],
            ambiguous_clusters=[],
            cache_hits=0,
            llm_failures=0,
        )
        registry = RegistryResult(
            entities=[
                RegisteredEntity(
                    "entity:alpha", "Alpha", "Model", "", "active", (), ("p1",), 1
                ),
                RegisteredEntity(
                    "entity:beta", "Beta", "Method", "", "active", (), ("p1",), 1
                ),
            ],
            profile_to_id={"source": "entity:alpha", "target": "entity:beta"},
            profile_to_name={"source": "Alpha", "target": "Beta"},
        )
        progress = {
            "all_keywords": {
                "1": {
                    "academic_paper_id": "p1",
                    "title": "Alpha uses Beta",
                    "keywords": ["Alpha", "Beta"],
                    "ontology": {"Alpha": "Model", "Beta": "Method"},
                }
            },
            "all_structured_relationships": [
                {
                    "source": "Alpha",
                    "source_type": "Model",
                    "relation": "uses",
                    "target": "Beta",
                    "target_type": "Method",
                    "paper_ids": ["p1"],
                    "evidence": "Alpha uses Beta",
                    "evidence_locations": [],
                }
            ],
        }
        schema = load_schema_catalog(
            METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
        )
        result = build_constraint_bundle(
            progress,
            [source, target],
            canonicalization,
            registry,
            CommunityResult({}, []),
            validation_quarantine=[],
            schema_version=schema.version,
            algorithm_version="v9",
            schema=schema,
            valid_paper_ids={"p1"},
        )
        self.assertEqual(result.bundle["relationships"], [])
        self.assertEqual(
            result.post_merge_quarantine[0]["failed_rules"],
            [
                "invalid_evidence_locations_after_canonicalization",
                "invalid_evidence_span_after_canonicalization",
            ],
        )

    def test_schema_evolution_local_sidecar_never_calls_llm(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            observations = root / "schema_observations.json"
            request = root / "schema_sidecar_request.json"
            output = root / "schema_candidates.json"
            observations.write_text(
                json.dumps(
                    {
                        "observations": [
                            {
                                "candidate_kind": "relation",
                                "candidate_key": "unmapped:coordinates_with",
                                "qualified": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            request.write_text(
                json.dumps(
                    {
                        "mode": "local",
                        "observations_path": observations.name,
                        "output_path": output.name,
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(
                sys,
                "argv",
                ["schema_evolution.py", "--request", str(request)],
            ):
                schema_evolution_main()
            result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["mode"], "local")
        self.assertEqual(result["candidate_count"], 1)
        self.assertEqual(result["llm_calls"], 0)


if __name__ == "__main__":
    unittest.main()
