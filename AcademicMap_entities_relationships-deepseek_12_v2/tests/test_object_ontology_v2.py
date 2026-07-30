from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"
DEEPSEEK6 = ROOT.parent / "AcademicMap_entities_relationships-deepseek_6"
DEEPSEEK10 = ROOT.parent / "AcademicMap_entities_relationships-deepseek_10"
sys.path.insert(0, str(METHODS))

from kg_constraints.schema import canonical_relation_key, load_schema_catalog


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ObjectOntologyV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entity_path = METHODS / "resources" / "ontology_entities.yaml"
        cls.relation_path = METHODS / "resources" / "ontology_relations.yaml"
        cls.entity_doc = yaml.safe_load(cls.entity_path.read_text(encoding="utf-8"))
        cls.relation_doc = yaml.safe_load(cls.relation_path.read_text(encoding="utf-8"))
        cls.schema = load_schema_catalog(
            METHODS / "kg_constraints" / "approved_schema_extensions.yaml"
        )

    def test_resource_and_constraint_schema_copies_are_identical(self) -> None:
        self.assertEqual(
            self.entity_path.read_bytes(),
            (METHODS / "ontology_entities.yaml").read_bytes(),
        )
        self.assertEqual(
            self.relation_path.read_bytes(),
            (METHODS / "ontology_relations.yaml").read_bytes(),
        )
        self.assertTrue(
            (METHODS / "resources" / "single_extraction_prompt.txt").is_file()
        )
        self.assertFalse((METHODS / "single_extraction_prompt.txt").exists())

    def test_object_is_role_based_without_changing_the_six_types(self) -> None:
        self.assertEqual(
            list(self.entity_doc["entity_types"]),
            [
                "Model",
                "Method",
                "Task",
                "Object",
                "Performance_Qualitative",
                "Performance_Quantitative",
            ],
        )
        self.assertEqual(
            self.entity_doc["entity_type_tie_break_priority"],
            [
                "Model",
                "Method",
                "Task",
                "Object",
                "Performance_Quantitative",
                "Performance_Qualitative",
            ],
        )
        definition = self.entity_doc["entity_types"]["Object"]["definition"]
        for term in ("UAV", "vehicle", "image", "video", "point cloud", "trajectory"):
            self.assertIn(term, definition)
        self.assertIn("what is being studied or acted on", definition)
        self.assertIn("not merely because", definition)

    def test_object_relation_pairs_cover_confirmed_roles(self) -> None:
        valid_pairs = (
            ("uses", "Method", "Object"),
            ("uses", "Model", "Object"),
            ("acts_on", "Task", "Object"),
            ("acts_on", "Method", "Object"),
            ("acts_on", "Model", "Object"),
            ("trained_on", "Method", "Object"),
            ("trained_on", "Model", "Object"),
            ("evaluated_on", "Method", "Object"),
            ("evaluated_on", "Model", "Object"),
            ("generates", "Task", "Object"),
            ("generates", "Method", "Object"),
            ("generates", "Model", "Object"),
            ("suffers_from", "Object", "Performance_Qualitative"),
            ("applied_to", "Method", "Object"),
            ("applied_to", "Model", "Object"),
            ("applied_to", "Model", "Task"),
        )
        for relation, source_type, target_type in valid_pairs:
            with self.subTest(relation=relation, pair=(source_type, target_type)):
                self.assertTrue(
                    self.schema.domain_range_valid(relation, source_type, target_type)
                )

    def test_relation_schema_references_only_known_entity_types(self) -> None:
        valid_types = set(self.entity_doc["entity_types"])
        for relation, spec in self.relation_doc["relation_types"].items():
            with self.subTest(relation=relation):
                self.assertTrue(set(spec.get("domain") or []).issubset(valid_types))
                self.assertTrue(set(spec.get("range") or []).issubset(valid_types))
                self.assertTrue(spec.get("definition"))
                self.assertTrue(spec.get("examples"))

    def test_relation_aliases_resolve_to_valid_schema_relations(self) -> None:
        aliases_doc = yaml.safe_load(
            (METHODS / "kg_constraints" / "relation_aliases.yaml").read_text(
                encoding="utf-8"
            )
        )
        for alias, relation in aliases_doc["relation_aliases"].items():
            with self.subTest(alias=alias):
                self.assertTrue(canonical_relation_key(alias))
                self.assertTrue(self.schema.relation_allowed(relation))

    def test_deepseek6_bundle_relations_replay_without_type_pair_violations(self) -> None:
        bundle_path = (
            DEEPSEEK6
            / "AcademicMap"
            / "outputs"
            / "unified_academic_map_bundle.json"
        )
        if not bundle_path.is_file():
            self.skipTest("DeepSeek 6 30-paper bundle is unavailable")
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        entity_types = {item["name"]: item["type"] for item in bundle["entities"]}
        invalid = []
        for item in bundle["relationships"]:
            relation = item.get("relation_label") or item.get("relation") or ""
            source_type = entity_types.get(item.get("source"), "")
            target_type = entity_types.get(item.get("target"), "")
            if not self.schema.domain_range_valid(relation, source_type, target_type):
                invalid.append(
                    (item.get("source"), relation, item.get("target"), source_type, target_type)
                )
        self.assertEqual(len(bundle["relationships"]), 301)
        self.assertEqual(invalid, [])

    def test_orphan_repair_behavior_is_byte_identical_to_deepseek10(self) -> None:
        if not DEEPSEEK10.is_dir():
            self.skipTest("DeepSeek 10 source is unavailable")
        unchanged = (
            "methods_relationship_code_2/resources/orphan_diagnosis_prompts.yaml",
            "methods_relationship_code_2/extraction/orphan_repair.py",
            "methods_relationship_code_2/extraction/runner.py",
        )
        for relative in unchanged:
            with self.subTest(path=relative):
                self.assertEqual(sha256(ROOT / relative), sha256(DEEPSEEK10 / relative))


if __name__ == "__main__":
    unittest.main()
