from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "AcademicMap_entities_relationships-deepseek_12"
BASELINE = ROOT / "SOURCE_BASELINE_SHA256.txt"


def test_v1_source_tree_matches_pre_optimization_hashes() -> None:
    assert SOURCE.is_dir(), f"source tree is missing: {SOURCE}"
    expected = {}
    for line in BASELINE.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        expected[relative] = digest
    actual_paths = sorted(path.relative_to(SOURCE).as_posix() for path in SOURCE.rglob("*") if path.is_file())
    assert actual_paths == sorted(expected)
    for relative in actual_paths:
        actual = hashlib.sha256((SOURCE / relative).read_bytes()).hexdigest()
        assert actual == expected[relative], relative
