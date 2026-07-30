from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"
sys.path.insert(0, str(METHODS))

from kg_constraints.config import load_constraint_config
from academicmap_pipeline.cli import parse_args


class DeepSeek10ProfileTests(unittest.TestCase):
    def test_five_ablation_profiles_enable_only_the_declared_features(self):
        config_dir = METHODS / "kg_constraints" / "ablation"
        expected = {
            "baseline": (False, False, False, "off", "off"),
            "synonym_only": (False, True, True, "shadow", "rules_llm"),
            "relation_only": (True, False, False, "shadow", "off"),
            "rules": (True, True, False, "shadow", "rules"),
            "full": (True, True, True, "shadow", "rules_llm"),
        }
        for profile, values in expected.items():
            config = load_constraint_config(config_dir / f"{profile}.yaml")
            flags = config.feature_flags()
            actual = (
                flags["relationship_constraints_enabled"],
                flags["entity_resolution_enabled"],
                flags["entity_edc_enabled"],
                config.constraint_mode,
                config.entity_resolution_mode,
            )
            self.assertEqual(actual, values, profile)

    def test_baseline_profile_forces_a_true_constraint_bypass(self):
        config = load_constraint_config(
            pipeline_profile="baseline",
            constraint_mode="shadow",
            schema_discovery_mode="llm",
        )
        self.assertEqual(config.constraint_mode, "off")
        self.assertEqual(config.entity_resolution_mode, "off")
        self.assertFalse(any(config.feature_flags().values()))

    def test_default_profile_uses_global_top8_resolution(self):
        config = load_constraint_config()
        self.assertEqual(config.pipeline_profile, "full")
        self.assertEqual(config.constraint_mode, "shadow")
        self.assertEqual(config.name_top_k, 8)
        self.assertEqual(config.profile_top_k, 8)
        self.assertEqual(config.name_min_similarity, 0.60)
        self.assertEqual(config.profile_min_similarity, 0.60)
        self.assertEqual(config.algorithm_version, "deepseek10-global-resolution-v1")

    def test_compatibility_entry_exposes_the_new_profile_without_dropping_old_cli(self):
        completed = subprocess.run(
            [sys.executable, "unified_pipeline.py", "--help"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--pipeline-profile", completed.stdout)
        self.assertIn("--constraint-mode", completed.stdout)
        self.assertIn("--incremental-raw-dir", completed.stdout)
        self.assertIn("--paper-workers", completed.stdout)

    def test_yaml_profile_is_not_overridden_by_an_implicit_cli_default(self):
        config_path = (
            METHODS / "kg_constraints" / "ablation" / "relation_only.yaml"
        )
        with patch.object(
            sys,
            "argv",
            ["unified_pipeline.py", "--constraint-config", str(config_path)],
        ):
            args = parse_args()
        self.assertIsNone(args.pipeline_profile)
        config = load_constraint_config(
            args.constraint_config,
            constraint_mode=args.constraint_mode,
            schema_discovery_mode=args.schema_discovery_mode,
            pipeline_profile=args.pipeline_profile,
        )
        self.assertEqual(config.pipeline_profile, "relation_only")
        self.assertEqual(config.schema_discovery_mode, "off")


if __name__ == "__main__":
    unittest.main()
