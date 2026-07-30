"""One-time mechanical splitter for the top-level unified pipeline."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "unified_pipeline.py"
PACKAGE = ROOT / "academicmap_pipeline"

GROUPS = {
    "settings.py": [
        "_add_methods_to_path",
        "_add_academic_to_path",
        "_load_key_value_file",
        "_normalize_openai_base_url",
        "_normalize_embedding_base_url",
        "load_academic_llm_settings",
        "apply_methods_llm_settings",
    ],
    "theme_stage.py": [
        "_slugify",
        "_paper_number",
        "load_records",
        "write_json",
        "write_theme_inputs",
        "merge_subdir_progress_to_root",
        "_paper_extraction_worker",
        "_theme_context",
        "_paper_task",
        "run_themes_parallel",
        "run_theme_pipeline",
        "_normalise_title",
        "_existing_progress_matches",
        "run_theme_pipeline_incremental",
        "run_all_themes",
    ],
    "academic_stage.py": [
        "run_academic_map_build",
        "build_academic_runtime_config",
        "_theme_counts",
        "save_academic_outputs",
        "run_academic_incremental_build",
    ],
    "bundle_stage.py": [
        "load_theme_frontend_bundles",
        "build_cross_theme_progress",
        "run_cross_theme_synonyms",
        "run_cross_theme_synonyms_measured",
        "build_indexes",
        "_normalise_dataset_fields",
        "_normalise_synonym_map",
        "_synonym_entries",
        "_quality_report",
        "build_unified_bundle",
    ],
    "quality.py": ["validate_pipeline_outputs", "run_quality_validation"],
    "cli.py": ["run_incremental_update", "parse_args", "_run_pipeline", "main"],
}

HEADERS = {
    "settings.py": '''"""Project paths and shared LLM configuration."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ACADEMIC_DIR = ROOT / "AcademicMap"
METHODS_DIR = ROOT / "methods_relationship_code_2"
DEFAULT_STRUCTURED = ACADEMIC_DIR / "data" / "processed" / "structured_output.json"
DEFAULT_ACADEMIC_BUNDLE = ACADEMIC_DIR / "outputs" / "academic_map_bundle.json"
DEFAULT_RAW_DIR = ACADEMIC_DIR / "data" / "raw"
DEFAULT_LLM_CONFIG = ACADEMIC_DIR / "llm_config.json"
DEFAULT_TAXONOMY = ACADEMIC_DIR / "outputs" / "paper_taxonomy_tree.json"
DEFAULT_GRAPH = ACADEMIC_DIR / "outputs" / "knowledge_graph.json"
DEFAULT_CSV = ACADEMIC_DIR / "outputs" / "research_database.csv"
DEFAULT_PLOT = ACADEMIC_DIR / "outputs" / "trend_plot.png"
DEFAULT_RUN_ROOT = ROOT / "runs" / "by_top_theme"
DEFAULT_OUTPUT = ACADEMIC_DIR / "outputs" / "unified_academic_map_bundle.json"
DEFAULT_CACHE = ROOT / "runtime" / "synonym_decisions.sqlite3"
''',
    "theme_stage.py": '''"""Prepare top-theme inputs and run per-paper extraction workers."""

from __future__ import annotations

import json
import multiprocessing
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .metrics import PipelineMetrics, add_counters, empty_counters, subtract_counters
from .settings import _add_methods_to_path, apply_methods_llm_settings
''',
    "academic_stage.py": '''"""Build or incrementally update AcademicMap classification outputs."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .metrics import PipelineMetrics
from .settings import ACADEMIC_DIR, _add_academic_to_path, _load_key_value_file
from .theme_stage import _normalise_title, load_records, write_json
''',
    "bundle_stage.py": '''"""Merge theme outputs and build the unified frontend bundle."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .metrics import PipelineMetrics, empty_counters, subtract_counters
from .settings import _add_methods_to_path, apply_methods_llm_settings
''',
    "quality.py": '''"""Validate final structured, taxonomy, and graph references."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .metrics import PipelineMetrics, empty_counters
''',
    "cli.py": '''"""Command-line orchestration for full and incremental runs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from .academic_stage import run_academic_incremental_build, run_academic_map_build
from .bundle_stage import (
    build_unified_bundle,
    load_theme_frontend_bundles,
    run_cross_theme_synonyms_measured,
)
from .metrics import PipelineMetrics, empty_counters
from .quality import run_quality_validation
from .settings import (
    DEFAULT_ACADEMIC_BUNDLE,
    DEFAULT_CACHE,
    DEFAULT_CSV,
    DEFAULT_GRAPH,
    DEFAULT_LLM_CONFIG,
    DEFAULT_OUTPUT,
    DEFAULT_PLOT,
    DEFAULT_RAW_DIR,
    DEFAULT_RUN_ROOT,
    DEFAULT_STRUCTURED,
    DEFAULT_TAXONOMY,
    _add_methods_to_path,
    load_academic_llm_settings,
)
from .theme_stage import load_records, run_themes_parallel, write_theme_inputs
''',
}

WRAPPER = '''"""Compatibility entry point for the reorganized AcademicMap pipeline."""

from academicmap_pipeline.academic_stage import (
    build_academic_runtime_config,
    run_academic_incremental_build,
    run_academic_map_build,
    save_academic_outputs,
)
from academicmap_pipeline.bundle_stage import (
    build_cross_theme_progress,
    build_indexes,
    build_unified_bundle,
    load_theme_frontend_bundles,
    run_cross_theme_synonyms,
    run_cross_theme_synonyms_measured,
)
from academicmap_pipeline.cli import _run_pipeline, main, parse_args, run_incremental_update
from academicmap_pipeline.quality import run_quality_validation, validate_pipeline_outputs
from academicmap_pipeline.settings import *
from academicmap_pipeline.theme_stage import (
    load_records,
    merge_subdir_progress_to_root,
    run_all_themes,
    run_theme_pipeline,
    run_theme_pipeline_incremental,
    run_themes_parallel,
    write_json,
    write_theme_inputs,
)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    requested = {name for names in GROUPS.values() for name in names}
    missing = requested - functions.keys()
    if missing:
        raise RuntimeError(f"missing pipeline functions: {sorted(missing)}")

    for filename, names in GROUPS.items():
        chunks = [
            "".join(lines[functions[name].lineno - 1 : functions[name].end_lineno]).rstrip()
            for name in names
        ]
        output = HEADERS[filename].rstrip() + "\n\n\n" + "\n\n\n".join(chunks) + "\n"
        (PACKAGE / filename).write_text(output, encoding="utf-8")

    SOURCE.write_text(WRAPPER, encoding="utf-8")


if __name__ == "__main__":
    main()
