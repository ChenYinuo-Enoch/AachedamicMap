from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"
sys.path.insert(0, str(METHODS))

from entity_resolution.entity_rules import approved_name_decision_key, load_approved_entity_decisions

KNOWN_WRONG = (
    ("Performance_Qualitative", "camera controllability", "uncontrolled decomposition"),
    ("Method", "flexible region prompting", "model-in-the-loop annotation pipeline"),
    ("Performance_Quantitative", "performance improvement", "target accuracy"),
    ("Performance_Qualitative", "effectiveness", "open-world capabilities"),
)


def test_known_wrong_merges_are_persistent_negative_decisions_and_gold_pairs() -> None:
    decisions = load_approved_entity_decisions(METHODS / "kg_constraints" / "approved_entity_decisions.yaml")
    gold = json.loads((ROOT / "benchmarks" / "entity_resolution_gold_v2.json").read_text(encoding="utf-8"))
    for entity_type, left, right in KNOWN_WRONG:
        key = approved_name_decision_key(entity_type=entity_type, left_name=left, right_name=right)
        assert decisions[key] == "DIFFERENT"
        assert any(
            pair["label"] == "DIFFERENT" and {pair["left"].casefold(), pair["right"].casefold()} == {left, right}
            for pair in gold["pairs"]
        )
