"""One-time mechanical splitter for deterministic synonym helpers."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DETECTOR = ROOT / "methods_relationship_code_2" / "synonyms" / "detector.py"
OUT_DIR = DETECTOR.parent

GROUPS = {
    "candidates.py": ["build_similarity_pairs", "build_auto_same_results"],
    "merge.py": ["_canonical_sort_key", "choose_canonical_name", "build_synonym_map_from_groups"],
}

HEADERS = {
    "candidates.py": '''"""Build and route embedding-similarity candidates deterministically."""

from __future__ import annotations

import logging
import math


logger = logging.getLogger("synonym_detector")
''',
    "merge.py": '''"""Choose canonical entity names and build the final synonym map."""

from __future__ import annotations

import logging


logger = logging.getLogger("synonym_detector")
''',
}

IMPORTS = '''
from .candidates import build_auto_same_results, build_similarity_pairs
from .merge import _canonical_sort_key, build_synonym_map_from_groups, choose_canonical_name
'''


def main() -> None:
    source = DETECTOR.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    removed: set[int] = set()

    for filename, names in GROUPS.items():
        chunks: list[str] = []
        for name in names:
            node = functions[name]
            chunks.append("".join(lines[node.lineno - 1 : node.end_lineno]).rstrip())
            removed.update(range(node.lineno - 1, node.end_lineno))
        output = HEADERS[filename].rstrip() + "\n\n\n" + "\n\n\n".join(chunks) + "\n"
        (OUT_DIR / filename).write_text(output, encoding="utf-8")

    compact = "".join(line for index, line in enumerate(lines) if index not in removed)
    marker = "from .cache import SynonymDecisionCache, decision_key\n"
    if marker not in compact:
        raise RuntimeError("detector import marker not found")
    compact = compact.replace(marker, marker + IMPORTS, 1)
    DETECTOR.write_text(compact, encoding="utf-8")


if __name__ == "__main__":
    main()
