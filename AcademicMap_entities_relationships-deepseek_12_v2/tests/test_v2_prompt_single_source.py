from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods_relationship_code_2"
sys.path.insert(0, str(ROOT))

from methods_relationship_code_2.extraction import resources
from methods_relationship_code_2.shared.resource_loader import (
    load_single_extraction_prompt,
    single_extraction_prompt_path,
)


def test_single_extraction_prompt_is_the_only_active_copy() -> None:
    expected = METHODS / "resources" / "single_extraction_prompt.txt"
    matches = sorted(METHODS.rglob("single_extraction_prompt.txt"))
    assert matches == [expected]
    assert single_extraction_prompt_path() == expected
    assert load_single_extraction_prompt() == expected.read_text(encoding="utf-8")
    assert resources._load_extraction_prompt().startswith("You are an expert assistant")
    runner_source = (METHODS / "extraction" / "runner.py").read_text(encoding="utf-8")
    assert "load_single_extraction_prompt" in runner_source
    assert "CANONICAL_PROMPT_TEMPLATE = load_single_extraction_prompt()" in runner_source


def test_prompt_manifest_hash_matches_canonical_resource() -> None:
    prompt = single_extraction_prompt_path()
    manifest = json.loads(
        (ROOT / "ONTOLOGY_CHANGE_MANIFEST.json").read_text(encoding="utf-8-sig")
    )
    actual = hashlib.sha256(prompt.read_bytes()).hexdigest()
    assert manifest["current_sha256"]["extraction_prompt"] == actual
