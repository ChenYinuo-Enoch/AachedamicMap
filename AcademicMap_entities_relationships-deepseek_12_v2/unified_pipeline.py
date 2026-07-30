"""Compatibility entry point for the reorganized AcademicMap pipeline."""

import argparse
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from types import ModuleType
from typing import Callable

import academicmap_pipeline.academic_stage as _academic_stage_module
import academicmap_pipeline.bundle_stage as _bundle_stage_module
import academicmap_pipeline.cli as _cli_module
import academicmap_pipeline.constraint_stage as _constraint_stage_module
import academicmap_pipeline.metrics as _metrics_module
import academicmap_pipeline.quality as _quality_module
import academicmap_pipeline.settings as _settings_module
import academicmap_pipeline.theme_stage as _theme_stage_module
from academicmap_pipeline.academic_stage import (
    _theme_counts,
    build_academic_runtime_config,
    run_academic_incremental_build,
    run_academic_map_build,
    save_academic_outputs,
)
from academicmap_pipeline.bundle_stage import (
    _normalise_dataset_fields,
    _normalise_synonym_map,
    _quality_report,
    _synonym_entries,
    build_cross_theme_progress,
    build_indexes,
    build_unified_bundle,
    load_theme_frontend_bundles,
    run_cross_theme_synonyms,
    run_cross_theme_synonyms_measured,
)
from academicmap_pipeline.cli import _run_pipeline, main, parse_args, run_incremental_update
from academicmap_pipeline.constraint_stage import (
    constraint_publication_inputs,
    rebuild_constrained_theme_views,
    run_constraint_outputs,
)
from academicmap_pipeline.metrics import (
    PipelineMetrics,
    add_counters,
    empty_counters,
    subtract_counters,
)
from academicmap_pipeline.quality import run_quality_validation, validate_pipeline_outputs
from academicmap_pipeline.settings import *
from academicmap_pipeline.settings import (
    _add_academic_to_path,
    _add_methods_to_path,
    _load_key_value_file,
    _normalize_embedding_base_url,
    _normalize_openai_base_url,
)
from academicmap_pipeline.theme_stage import (
    _existing_progress_matches,
    _normalise_title,
    _paper_extraction_worker,
    _paper_number,
    _paper_task,
    _slugify,
    _theme_context,
    load_records,
    merge_subdir_progress_to_root,
    run_all_themes,
    run_theme_pipeline,
    run_theme_pipeline_incremental,
    run_themes_parallel,
    write_json,
    write_theme_inputs,
)


_COMPATIBILITY_MODULES = (
    _settings_module,
    _academic_stage_module,
    _theme_stage_module,
    _bundle_stage_module,
    _quality_module,
    _metrics_module,
    _cli_module,
    _constraint_stage_module,
)
_COMPATIBILITY_FORWARD_TARGETS = {
    name: tuple(module for module in _COMPATIBILITY_MODULES if hasattr(module, name))
    for name in tuple(globals())
}


class _LegacyCompatibilityModule(ModuleType):
    _forward_targets = _COMPATIBILITY_FORWARD_TARGETS

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        for target in type(self)._forward_targets.get(name, ()):
            setattr(target, name, value)


if __name__ != "__main__":
    sys.modules[__name__].__class__ = _LegacyCompatibilityModule


if __name__ == "__main__":
    main()
