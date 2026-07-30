from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "methods_relationship_code_2"))

from methods_relationship_code_2.kg_constraints.validation import build_exact_evidence_span


def test_exact_character_spans_round_trip_to_document() -> None:
    record = {
        "title": "A Study",
        "abstract": "Alpha Model uses Beta Dataset. The result is strong.",
    }
    span, error = build_exact_evidence_span(
        record, source="Alpha Model", relation="uses", target="Beta Dataset"
    )
    assert error == ""
    assert span is not None
    document = record[span["document_field"]]
    for key in ("source_mention", "relation_trigger", "target_mention"):
        item = span[key]
        assert document[item["start"]:item["end"]] == item["text"]
    assert span["sentence_text"] == "Alpha Model uses Beta Dataset."
    assert span["evidence_source"] == "title_or_abstract"
    assert span["exact_match"] is True
    assert span["index_convention"] == "python_start_inclusive_end_exclusive"


def test_relation_trigger_can_be_exact_contiguous_original_text() -> None:
    record = {"title": "", "abstract": "Alpha Model is evaluated on Beta Dataset."}
    span, error = build_exact_evidence_span(
        record, source="Alpha Model", relation="evaluated_on", target="Beta Dataset"
    )
    assert error == ""
    assert span is not None
    assert span["relation_trigger"]["text"] == "evaluated on"
