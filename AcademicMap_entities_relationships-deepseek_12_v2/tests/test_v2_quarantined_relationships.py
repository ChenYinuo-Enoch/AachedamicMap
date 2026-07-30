from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "methods_relationship_code_2"))

from kg_constraints.schema import load_schema_catalog
from kg_constraints.validation import validate_run_progress


def test_rejected_relationship_is_quarantined_with_audit_fields(tmp_path: Path) -> None:
    theme = tmp_path / "theme-a"
    methods = theme / "methods_run"
    methods.mkdir(parents=True)
    (theme / "theme_meta.json").write_text(json.dumps({"top_theme": "Theme A"}), encoding="utf-8")
    progress = {
        "all_keywords": {"1": {
            "academic_paper_id": "p1", "title": "Alpha Model uses Beta Method",
            "keywords": ["Alpha Model", "Beta Method"],
            "ontology": {"Alpha Model": "Model", "Beta Method": "Method"},
        }},
        "all_structured_relationships": [{
            "source": "Alpha Model", "source_type": "Model", "relation": "uses",
            "target": "Beta Method", "target_type": "Method", "paper_id": "p1",
            "paper_ids": ["p1"], "evidence": "A paraphrase not in the paper",
        }],
    }
    (methods / "progress.json").write_text(json.dumps(progress), encoding="utf-8")
    schema = load_schema_catalog(ROOT / "methods_relationship_code_2" / "kg_constraints" / "approved_schema_extensions.yaml")
    result = validate_run_progress(
        tmp_path,
        [{"paper_id": "p1", "title": "Alpha Model uses Beta Method", "abstract": ""}],
        schema,
    )
    assert result.accepted_relation_count == 0
    assert len(result.quarantine) == 1
    item = result.quarantine[0]
    assert item["relationship_id"].startswith("quarantine:")
    assert item["original_evidence"] == "A paraphrase not in the paper"
    assert item["rejection_reason"] in item["failed_rules"]
    assert item["validation_stage"] == "pre_canonicalization_evidence_and_schema"
    assert result.merged_progress["quarantined_relationships"] == result.quarantine
