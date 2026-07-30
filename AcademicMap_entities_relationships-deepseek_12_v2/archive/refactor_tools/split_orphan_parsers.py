"""One-time mechanical splitter for pure orphan-repair response parsers."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "methods_relationship_code_2" / "extraction" / "runner.py"
OUTPUT = RUNNER.parent / "orphan_repair.py"
FUNCTIONS = ["_parse_entity_type_choice", "_parse_orphan_diagnose_response"]

HEADER = '''"""Parse the model decisions used by orphan entity and endpoint repair."""

from __future__ import annotations

import re

from ..shared.request_metrics import clean_reasoning_output
'''

IMPORTS = '''
from .orphan_repair import _parse_entity_type_choice, _parse_orphan_diagnose_response
'''


def main() -> None:
    source = RUNNER.read_text(encoding="utf-8")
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
    marker = "from .output_store import (\n"
    if marker not in compact:
        raise RuntimeError("runner import marker not found")
    compact = compact.replace(marker, IMPORTS + marker, 1)
    RUNNER.write_text(compact, encoding="utf-8")


if __name__ == "__main__":
    main()
