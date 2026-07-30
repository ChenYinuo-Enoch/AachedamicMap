"""One-time mechanical splitter for synonym normalization helpers."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "methods_relationship_code_2" / "synonyms" / "pipeline.py"
OUTPUT = PIPELINE.parent / "normalization.py"

FUNCTIONS = [
    "_resolve_transitive",
    "_surface_key",
    "_surface_canonical_score",
    "_build_surface_synonym_map",
    "_pre_normalize_rels",
    "_apply_synonym_map_string",
    "_apply_synonym_map",
]

HEADER = '''"""Deterministic surface normalization and synonym replacement."""

from __future__ import annotations

import re
import unicodedata


_SURFACE_HYPHENS = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
})
_SELF_DUP_PAREN = re.compile(r'([\\w][\\w\\s\\-/:.]+?)\\s+\\(\\1\\)', re.IGNORECASE)
_NESTED_PAREN = re.compile(r'([\\w][\\w\\s\\-/:.]+?) \\(\\1 \\(([^)]+)\\)\\)')
_INLINE_PAREN = re.compile(r'\\s+\\([^).\\n]{1,30}\\)')
'''

IMPORTS = '''
from .normalization import (
    _apply_synonym_map,
    _apply_synonym_map_string,
    _build_surface_synonym_map,
    _pre_normalize_rels,
    _resolve_transitive,
    _surface_canonical_score,
    _surface_key,
)
'''


def main() -> None:
    source = PIPELINE.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    chunks: list[str] = []
    removed: set[int] = set()
    for name in FUNCTIONS:
        node = functions[name]
        chunks.append("".join(lines[node.lineno - 1 : node.end_lineno]).rstrip())
        removed.update(range(node.lineno - 1, node.end_lineno))

    OUTPUT.write_text(HEADER.rstrip() + "\n\n\n" + "\n\n\n".join(chunks) + "\n", encoding="utf-8")
    compact = "".join(line for index, line in enumerate(lines) if index not in removed)
    marker = "from .detector import detect_synonyms as _detect_synonyms\n"
    if marker not in compact:
        raise RuntimeError("pipeline import marker not found")
    compact = compact.replace(marker, marker + IMPORTS, 1)
    PIPELINE.write_text(compact, encoding="utf-8")


if __name__ == "__main__":
    main()
