"""One-time mechanical splitter used while creating the deepseek_7 layout."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "methods_relationship_code_2" / "extraction" / "runner.py"
OUT_DIR = RUNNER.parent


GROUPS = {
    "paper_parser.py": [
        "progress_slot_key",
        "_completed_tokens",
        "_keywords_raw_header_line",
        "parse_papers",
    ],
    "resources.py": [
        "_ontology_entities_document",
        "get_valid_entity_types",
        "_valid_entity_types_prompt_fragment",
        "_render_ontology_block",
        "_render_relation_ontology_block",
        "_load_extraction_prompt",
        "_load_orphan_prompts",
    ],
    "normalization.py": [
        "_strip_trailing_paren_label",
        "_ontology_strip_keys_like_keywords",
        "_validate_extraction",
        "_relation_surfaces",
        "_relation_surface_key_pairs",
        "_canonical_relation_key",
        "_collapse_repeated_phrases",
        "normalize_entity_name",
        "_relationship_statement",
        "_paper_id_for_relationship",
        "_entity_type_lookup",
        "_structured_lookup",
        "_reject_relationship_reason",
        "finalize_structured_relationships",
        "_parse_relationship_triplet",
        "_parse_relationship_endpoints",
        "_replace_standalone_abbreviation",
        "_validate_relationship_endpoints",
    ],
    "response_parser.py": [
        "_parse_relationship_json_array",
        "_structured_relations_from_section",
        "parse_extraction_response",
    ],
}


HEADERS = {
    "paper_parser.py": '''"""Parse the legacy Paper N text format and derive stable run slots."""

from __future__ import annotations

import re
''',
    "resources.py": '''"""Load extraction prompts and ontology resources without depending on CWD."""

from __future__ import annotations

from ..resources import resource_path


PROMPT_FILE = "single_extraction_prompt.txt"
ONTOLOGY_FILE = "ontology_entities.yaml"
RELATION_ONTOLOGY_FILE = "ontology_relations.yaml"
ORPHAN_PROMPTS_FILE = "orphan_diagnosis_prompts.yaml"
_ONTOLOGY_ENTITIES_DOC: dict | None = None
_ORPHAN_PROMPTS_CACHE: dict | None = None
''',
    "normalization.py": '''"""Deterministic entity and relationship normalization rules."""

from __future__ import annotations

import logging
import re

from ..resources import resource_path
from .paper_parser import progress_slot_key


logger = logging.getLogger("extract")
RELATION_ONTOLOGY_FILE = "ontology_relations.yaml"
_TRAILING_PAREN_IN_LABEL = re.compile(r"\\s*\\([^)]+\\)$")
_RELATION_SURFACES_CACHE: tuple[str, ...] | None = None
_RELATION_SURFACE_KEY_CACHE: tuple[tuple[str, str], ...] | None = None
GENERIC_ENTITY_NAMES = {
    "accuracy", "adaptability", "bias", "efficiency", "effectiveness",
    "generalization", "performance", "robustness", "scalability", "safety",
    "quality", "result", "results", "score", "scores",
}
''',
    "response_parser.py": '''"""Parse structured sections returned by the extraction model."""

from __future__ import annotations

import json
import re

from ..shared.request_metrics import clean_reasoning_output
from .normalization import (
    _canonical_relation_key,
    _parse_relationship_triplet,
    _relationship_statement,
    normalize_entity_name,
)
from .resources import get_valid_entity_types
''',
}


IMPORT_BLOCK = '''
from .normalization import (
    _canonical_relation_key,
    _collapse_repeated_phrases,
    _entity_type_lookup,
    _ontology_strip_keys_like_keywords,
    _parse_relationship_endpoints,
    _parse_relationship_triplet,
    _reject_relationship_reason,
    _relationship_statement,
    _replace_standalone_abbreviation,
    _strip_trailing_paren_label,
    _structured_lookup,
    _validate_extraction,
    _validate_relationship_endpoints,
    finalize_structured_relationships,
    normalize_entity_name,
)
from .paper_parser import (
    _completed_tokens,
    _keywords_raw_header_line,
    parse_papers,
    progress_slot_key,
)
from .resources import (
    _load_extraction_prompt,
    _load_orphan_prompts,
    _ontology_entities_document,
    _render_ontology_block,
    _render_relation_ontology_block,
    _valid_entity_types_prompt_fragment,
    get_valid_entity_types,
)
from .response_parser import (
    _parse_relationship_json_array,
    _structured_relations_from_section,
    parse_extraction_response,
)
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

    selected: set[str] = set()
    removed_lines: set[int] = set()
    for filename, names in GROUPS.items():
        chunks: list[str] = []
        for name in names:
            node = functions[name]
            selected.add(name)
            chunks.append("".join(lines[node.lineno - 1 : node.end_lineno]).rstrip())
            removed_lines.update(range(node.lineno - 1, node.end_lineno))
        output = HEADERS[filename].rstrip() + "\n\n\n" + "\n\n\n".join(chunks) + "\n"
        (OUT_DIR / filename).write_text(output, encoding="utf-8")

    expected = {name for names in GROUPS.values() for name in names}
    if selected != expected:
        raise RuntimeError(f"split mismatch: {sorted(expected - selected)}")

    compact = "".join(line for index, line in enumerate(lines) if index not in removed_lines)
    marker = "LEGACY_MODULE_DIR = Path(__file__).resolve().parents[1]\n"
    if marker not in compact:
        raise RuntimeError("runner import marker not found")
    compact = compact.replace(marker, marker + IMPORT_BLOCK, 1)
    RUNNER.write_text(compact, encoding="utf-8")


if __name__ == "__main__":
    main()
