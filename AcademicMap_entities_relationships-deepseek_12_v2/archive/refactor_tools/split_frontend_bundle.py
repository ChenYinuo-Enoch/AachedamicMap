"""One-time mechanical splitter for frontend bundle parsers."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "methods_relationship_code_2" / "bundle" / "frontend.py"
PARSERS = FRONTEND.parent / "parsers.py"

FUNCTIONS = [
    "_slugify",
    "_collapse_repeated_phrases",
    "normalize_entity_name",
    "_paper_id_from_index",
    "_read_json",
    "_surface_from_yaml_key",
    "_load_verb_phrases_and_keys",
    "_compile_verb_patterns",
    "parse_relationship_line",
    "_canonicalize_name",
    "_canonicalize_statement",
    "_surface_key",
    "_surface_canonical_score",
    "_augment_surface_synonyms",
    "parse_keywords_global",
    "load_papers",
    "load_per_paper_relationships",
    "infer_relationship_papers",
    "_canonical_relation_key",
    "_relationship_statement",
    "_reject_relationship_reason",
    "_group_relationship",
    "_read_structured_relationship_items",
    "load_structured_relationships",
    "_finalize_grouped_relationships",
    "load_relationships",
    "load_academic_records",
]

HEADER = '''"""Read and normalize per-paper extraction artifacts for bundle construction."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from ..resources import resource_path


EXTRA_VERB_SURFACE_TO_KEY: dict[str, str] = {"evaluated on": "evaluated_on"}
GENERIC_ENTITY_NAMES = {
    "accuracy", "adaptability", "bias", "efficiency", "effectiveness",
    "generalization", "performance", "robustness", "scalability", "safety",
    "quality", "result", "results", "score", "scores",
}
_SURFACE_HYPHENS = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
})
'''

IMPORTS = '''
from .parsers import (
    _augment_surface_synonyms,
    _canonical_relation_key,
    _canonicalize_name,
    _canonicalize_statement,
    _compile_verb_patterns,
    _finalize_grouped_relationships,
    _group_relationship,
    _load_verb_phrases_and_keys,
    _paper_id_from_index,
    _read_json,
    _read_structured_relationship_items,
    _reject_relationship_reason,
    _relationship_statement,
    _slugify,
    infer_relationship_papers,
    load_academic_records,
    load_papers,
    load_per_paper_relationships,
    load_relationships,
    load_structured_relationships,
    normalize_entity_name,
    parse_keywords_global,
    parse_relationship_line,
)
'''


def main() -> None:
    source = FRONTEND.read_text(encoding="utf-8")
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

    PARSERS.write_text(HEADER.rstrip() + "\n\n\n" + "\n\n\n".join(chunks) + "\n", encoding="utf-8")
    compact = "".join(line for index, line in enumerate(lines) if index not in removed)
    marker = "from ..resources import resource_path\n"
    if marker not in compact:
        raise RuntimeError("frontend import marker not found")
    compact = compact.replace(marker, marker + IMPORTS, 1)
    FRONTEND.write_text(compact, encoding="utf-8")


if __name__ == "__main__":
    main()
