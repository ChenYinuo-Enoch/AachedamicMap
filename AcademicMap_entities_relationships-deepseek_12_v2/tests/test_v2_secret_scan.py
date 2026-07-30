from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "secret_scan.py"
SPEC = importlib.util.spec_from_file_location("academicmap_secret_scan", MODULE_PATH)
assert SPEC and SPEC.loader
secret_scan = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = secret_scan
SPEC.loader.exec_module(secret_scan)


def test_repository_secret_scan_is_clean() -> None:
    assert secret_scan.scan() == []


def test_legacy_plaintext_key_file_is_absent() -> None:
    assert not (ROOT / "AcademicMap" / "openai_api_key.txt").exists()


def test_environment_template_contains_names_only() -> None:
    lines = (ROOT / "AcademicMap" / ".env.example").read_text(encoding="utf-8").splitlines()
    assert set(lines) == {
        "OPENAI_API_KEY=",
        "OPENAI_BASE_URL=",
        "EMBEDDING_API_KEY=",
        "ACADEMICMAP_ADMIN_TOKEN=",
    }
