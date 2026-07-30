from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEEPSEEK6 = ROOT.parent / "AcademicMap_entities_relationships-deepseek_6"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AblationAlignmentTests(unittest.TestCase):
    def test_deepseek11_structure_and_ontology_delta_are_locked(self):
        manifest = json.loads(
            (ROOT / "ONTOLOGY_CHANGE_MANIFEST.json").read_text(encoding="utf-8-sig")
        )
        protected = manifest["current_sha256"]
        resource_paths = {
            "extraction_prompt": ROOT / "methods_relationship_code_2" / "resources" / "single_extraction_prompt.txt",
            "entity_ontology": ROOT / "methods_relationship_code_2" / "resources" / "ontology_entities.yaml",
            "relation_ontology": ROOT / "methods_relationship_code_2" / "resources" / "ontology_relations.yaml",
            "relation_aliases": ROOT / "methods_relationship_code_2" / "kg_constraints" / "relation_aliases.yaml",
        }
        for name, path in resource_paths.items():
            self.assertEqual(sha256(path), protected[name], name)

        required_modules = (
            ROOT / "academicmap_pipeline" / "cli.py",
            ROOT / "academicmap_pipeline" / "constraint_stage.py",
            ROOT / "academicmap_pipeline" / "metrics.py",
            ROOT / "methods_relationship_code_2" / "entity_resolution" / "canonicalization.py",
            ROOT / "methods_relationship_code_2" / "kg_constraints" / "pipeline.py",
        )
        self.assertTrue(all(path.is_file() for path in required_modules))
        metrics_source = (ROOT / "academicmap_pipeline" / "metrics.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("capture_timing_record", metrics_source)
        self.assertIn("time.perf_counter()", metrics_source)
        self.assertIn('"constraint_pipeline"', metrics_source)
        entry_source = (ROOT / "unified_pipeline.py").read_text(encoding="utf-8")
        self.assertIn("from academicmap_pipeline.cli import", entry_source)

    def test_off_mode_matches_deepseek6_with_frozen_inputs(self):
        if not DEEPSEEK6.is_dir():
            self.skipTest("adjacent DeepSeek 6 baseline is unavailable")

        harness = textwrap.dedent(
            r"""
            import hashlib
            import json
            import os
            import sys
            from pathlib import Path

            project = Path(sys.argv[1]).resolve()
            work = Path(sys.argv[2]).resolve()
            result_path = Path(sys.argv[3]).resolve()
            sys.path.insert(0, str(project))
            os.chdir(project)
            import unified_pipeline as pipeline

            work.mkdir(parents=True, exist_ok=True)
            structured_path = work / "structured.json"
            academic_path = work / "academic.json"
            cross_path = work / "cross.json"
            progress_path = work / "progress.json"
            output_path = work / "unified.json"

            structured = [{
                "paper_id": "paper-1",
                "title": "Frozen Paper",
                "abstract": "Alpha uses Beta.",
                "top_theme": "Theme A",
                "research_field": "Field A",
                "method_family": "Family A",
                "method_design": "Design A",
                "taxonomy_path": ["Theme A", "Field A", "Family A", "Design A"],
                "datasets": ["Dataset A"],
            }]
            academic = {
                "meta": {"source": "frozen"},
                "taxonomy_tree": {"children": []},
                "graph": {"nodes": [], "edges": []},
                "method_graph": {"nodes": [], "edges": []},
            }
            cross = {
                "meta": {"source": "frozen"},
                "papers": [{"paper_id": "1", "title": "Frozen Paper"}],
                "entities": [
                    {
                        "id": "entity-alpha",
                        "name": "Alpha",
                        "type": "Method",
                        "paper_ids": ["1"],
                        "relation_count": 1,
                    },
                    {
                        "id": "entity-beta",
                        "name": "Beta",
                        "type": "Task",
                        "paper_ids": ["1"],
                        "relation_count": 1,
                    },
                ],
                "relationships": [{
                    "id": "relation-1",
                    "source": "Alpha",
                    "relation_label": "uses",
                    "target": "Beta",
                    "paper_ids": ["1"],
                    "statements": ["Alpha uses Beta."],
                    "evidence": ["Alpha uses Beta."],
                }],
                "graph": {"nodes": [], "edges": []},
                "synonym_map": {"Alpha Method": "Alpha"},
                "rejected_relationships": [],
            }
            progress = {
                "completed_indices": [1],
                "all_keywords": {"1": ["Alpha", "Beta"]},
                "all_structured_relationships": cross["relationships"],
                "rejected_relationships": [],
            }
            for path, payload in (
                (structured_path, structured),
                (academic_path, academic),
                (cross_path, cross),
                (progress_path, progress),
            ):
                path.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            protected = (structured_path, cross_path, progress_path)
            before = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in protected
            }
            theme_bundle = dict(cross)
            theme_bundle["_theme_meta"] = {"top_theme": "Theme A"}
            themes = [theme_bundle]

            if hasattr(pipeline, "run_constraint_outputs"):
                pipeline._add_methods_to_path()
                from kg_constraints.config import ConstraintConfig

                result = pipeline.run_constraint_outputs(
                    run_root=work / "runs",
                    structured_path=structured_path,
                    academic_bundle_path=academic_path,
                    baseline_cross_bundle_path=cross_path,
                    baseline_theme_bundles=themes,
                    output_path=output_path,
                    llm_settings={},
                    constraint_config=ConstraintConfig(
                        constraint_mode="off",
                        schema_discovery_mode="off",
                    ),
                    metrics=None,
                )
                selected_cross, selected_themes = pipeline.constraint_publication_inputs(
                    "off",
                    cross_path,
                    result.candidate_cross_bundle_path,
                    themes,
                )
            else:
                selected_cross, selected_themes = cross_path, themes

            pipeline.build_unified_bundle(
                academic_path,
                structured_path,
                selected_cross,
                selected_themes,
                output_path,
            )
            after = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in protected
            }
            result_path.write_text(
                json.dumps(
                    {
                        "bundle": json.loads(output_path.read_text(encoding="utf-8")),
                        "before": before,
                        "after": after,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            """
        )

        with tempfile.TemporaryDirectory() as temp:
            temp_root = Path(temp)
            outputs = {}
            for name, project in (("deepseek6", DEEPSEEK6), ("deepseek10", ROOT)):
                work = temp_root / name
                result_path = temp_root / f"{name}.json"
                environment = dict(os.environ)
                environment["PYTHONDONTWRITEBYTECODE"] = "1"
                completed = subprocess.run(
                    [sys.executable, "-c", harness, str(project), str(work), str(result_path)],
                    cwd=project,
                    env=environment,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(
                    completed.returncode,
                    0,
                    f"{name}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
                )
                outputs[name] = json.loads(result_path.read_text(encoding="utf-8"))

        self.assertEqual(outputs["deepseek6"]["bundle"], outputs["deepseek10"]["bundle"])
        for output in outputs.values():
            self.assertEqual(output["before"], output["after"])


if __name__ == "__main__":
    unittest.main()
