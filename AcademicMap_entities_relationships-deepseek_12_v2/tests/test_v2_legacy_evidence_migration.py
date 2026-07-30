from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "methods_relationship_code_2"))

from methods_relationship_code_2.kg_constraints.validation import build_exact_evidence_span


def test_legacy_relation_is_verified_only_when_mentions_are_unique() -> None:
    record = {"title": "", "abstract": "Alpha Model uses Beta Dataset."}
    span, error = build_exact_evidence_span(
        record, source="Alpha Model", relation="uses", target="Beta Dataset"
    )
    assert error == ""
    assert span is not None


def test_legacy_relation_with_ambiguous_or_missing_text_is_unverified() -> None:
    ambiguous = {"title": "Alpha Model", "abstract": "Alpha Model uses Beta Dataset."}
    span, error = build_exact_evidence_span(
        ambiguous, source="Alpha Model", relation="uses", target="Beta Dataset"
    )
    assert span is None
    assert error == "ambiguous_text"

    missing = {"title": "", "abstract": "A system uses a dataset."}
    span, error = build_exact_evidence_span(
        missing, source="Alpha Model", relation="uses", target="Beta Dataset"
    )
    assert span is None
    assert error == "text_not_found"
