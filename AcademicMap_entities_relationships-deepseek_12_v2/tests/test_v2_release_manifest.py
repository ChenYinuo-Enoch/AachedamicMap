from __future__ import annotations

import hashlib
import json
from pathlib import Path

from academicmap_pipeline.versioning import build_release_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_release_manifest_has_exact_v2_component_versions() -> None:
    manifest = build_release_manifest(
        ROOT,
        config_path=ROOT / "methods_relationship_code_2" / "kg_constraints" / "configs" / "precision_first_v2.yaml",
        model_name="mock-model",
        embedding_model_name="mock-embedding",
    )
    required = {
        "git_commit", "project_version", "pipeline_version", "entity_resolution_version",
        "relation_evidence_version", "web_version", "config_sha256", "ontology_sha256",
        "prompt_sha256", "python_version", "dependency_fingerprint", "model_name",
        "embedding_model_name", "created_at",
    }
    assert required <= manifest.keys()
    assert manifest["project_version"] == "0.12.0-v2"
    assert manifest["entity_resolution_version"] == "precision-first-v2"
    assert manifest["relation_evidence_version"] == "evidence-span-v1"
    assert manifest["web_version"] == "modular-web-v2"
    prompt = ROOT / "methods_relationship_code_2" / "resources" / "single_extraction_prompt.txt"
    assert manifest["prompt_sha256"] == hashlib.sha256(prompt.read_bytes()).hexdigest()
