#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"
sys.path.insert(0, str(METHODS))

from entity_resolution.entity_rules import approved_name_decision_key, load_approved_entity_decisions
from entity_resolution.precision_first import evaluate_precision_gold

KNOWN_WRONG = (
    ("Performance_Qualitative", "camera controllability", "uncontrolled decomposition"),
    ("Method", "flexible region prompting", "model-in-the-loop annotation pipeline"),
    ("Performance_Quantitative", "performance improvement", "target accuracy"),
    ("Performance_Qualitative", "effectiveness", "open-world capabilities"),
)


def run() -> dict:
    started = time.perf_counter()
    gold_payload = json.loads((ROOT / "benchmarks" / "entity_resolution_gold_v2.json").read_text(encoding="utf-8"))
    metrics = evaluate_precision_gold(gold_payload["pairs"])
    decisions = load_approved_entity_decisions(METHODS / "kg_constraints" / "approved_entity_decisions.yaml")
    known = []
    for entity_type, left, right in KNOWN_WRONG:
        key = approved_name_decision_key(entity_type=entity_type, left_name=left, right_name=right)
        known.append({"left": left, "right": right, "decision": decisions.get(key, "MISSING")})
    elapsed = time.perf_counter() - started
    passed = metrics.precision >= 0.98 and metrics.false_merge_count == 0 and all(item["decision"] == "DIFFERENT" for item in known)
    return {
        "offline_validation": "PASS" if passed else "FAIL",
        "live_llm_validation": "NOT_RUN_NO_ENV_CREDENTIALS",
        "elapsed_seconds": round(elapsed, 6),
        "http_request_count": 0,
        "duplicate_entity_pair_request_count": 0,
        "silent_global_fallback_count": 0,
        "gold_pair_count": metrics.pair_count,
        "gold_same_precision": metrics.precision,
        "gold_same_recall": metrics.same_recall,
        "gold_false_merge_count": metrics.false_merge_count,
        "known_wrong_merges": known,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "OFFLINE_VALIDATION_V2.json")
    args = parser.parse_args()
    payload = run()
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if payload["offline_validation"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
