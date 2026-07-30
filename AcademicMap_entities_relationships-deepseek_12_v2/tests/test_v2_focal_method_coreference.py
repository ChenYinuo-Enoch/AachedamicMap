from __future__ import annotations

from methods_relationship_code_2.entity_resolution.focal_method import (
    resolve_focal_method_coreferences,
)


def test_focal_method_requires_explicit_introduction_and_records_support() -> None:
    record = {
        "title": "AlphaNet for classification",
        "abstract": "We propose AlphaNet for image classification. Our method improves accuracy.",
    }
    result = resolve_focal_method_coreferences(
        record,
        [
            {"name": "AlphaNet", "type": "Model"},
            {"name": "Image Classification", "type": "Task"},
        ],
    )
    assert result["focal_method_name"] == "AlphaNet"
    assert result["focal_method_type"] == "Model"
    assert result["coreferences"] == [
        {
            "surface_form": "our method",
            "resolved_entity_name": "AlphaNet",
            "resolved_entity_id": "",
            "resolution_rule": "explicit_we_propose_then_coreference",
            "supporting_sentence": "Our method improves accuracy.",
            "introduction_sentence": "We propose AlphaNet for image classification.",
            "confidence": 1.0,
        }
    ]


def test_unique_model_without_explicit_introduction_is_not_resolved() -> None:
    record = {"title": "AlphaNet", "abstract": "Our method improves accuracy."}
    result = resolve_focal_method_coreferences(
        record, [{"name": "AlphaNet", "type": "Model"}]
    )
    assert result["focal_method_name"] == ""
    assert result["coreferences"] == []


def test_multiple_explicit_methods_fail_closed() -> None:
    record = {
        "title": "Comparison",
        "abstract": "We propose AlphaNet. We also propose BetaNet. Our framework is robust.",
    }
    result = resolve_focal_method_coreferences(
        record,
        [
            {"name": "AlphaNet", "type": "Model"},
            {"name": "BetaNet", "type": "Model"},
        ],
    )
    assert result["focal_method_name"] == ""
    assert result["coreferences"] == []
