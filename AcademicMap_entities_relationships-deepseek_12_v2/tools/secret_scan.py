#!/usr/bin/env python3
"""Fail closed when committed V2 source files contain credential-like values."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {
    ".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".venv",
    "__pycache__", ".venv-v2", "runtime", "runtime-dev", "runs", "secrets",
}
SKIP_SUFFIXES = {
    ".db", ".gif", ".ico", ".jpeg", ".jpg", ".pdf", ".png", ".pyc",
    ".sqlite", ".sqlite3", ".woff", ".woff2", ".zip",
}
PLACEHOLDERS = {"", "none", "null", "replace-me", "your-token", "your-api-key"}
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]+$")
PATTERNS = (
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
)
ASSIGNMENT = re.compile(
    r"(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret)\b"
    r"\s*[:=]\s*[\"']([^\"']{16,})[\"']"
)
ENV_ASSIGNMENT = re.compile(
    r"(?i)^\s*(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret)"
    r"\s*=\s*([A-Za-z0-9._~+/=-]{16,})"
)


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    detector: str


def _candidate_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in paths:
        if root.is_file():
            files.append(root)
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
                continue
            if path.suffix.lower() in SKIP_SUFFIXES:
                continue
            if path.resolve() == Path(__file__).resolve():
                continue
            files.append(path)
    return sorted(set(files))


def scan(paths: list[Path] | None = None) -> list[Finding]:
    findings: list[Finding] = []
    for path in _candidate_files(paths or [ROOT]):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            for name, pattern in PATTERNS:
                if pattern.search(line):
                    findings.append(Finding(str(path.relative_to(ROOT)), number, name))
            assignments = list(ASSIGNMENT.finditer(line))
            env_match = (
                ENV_ASSIGNMENT.search(line)
                if path.name.startswith(".env")
                or path.suffix.lower() in {".cfg", ".conf", ".ini", ".ps1", ".sh"}
                else None
            )
            if env_match:
                assignments.append(env_match)
            for match in assignments:
                raw_value = match.group(1).strip()
                value = raw_value.lower()
                if value in PLACEHOLDERS or ENV_NAME.fullmatch(raw_value):
                    continue
                findings.append(
                    Finding(str(path.relative_to(ROOT)), number, "nonempty_secret_assignment")
                )
    return sorted(set(findings), key=lambda item: (item.path, item.line, item.detector))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    findings = scan([path.resolve() for path in args.paths] if args.paths else None)
    for finding in findings:
        print(f"{finding.path}:{finding.line}: {finding.detector}")
    print(f"SECRET_SCAN_FILES_ROOT={ROOT}")
    print(f"SECRET_SCAN_FINDING_COUNT={len(findings)}")
    print(f"SECRET_SCAN={'PASS' if not findings else 'FAIL'}")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
