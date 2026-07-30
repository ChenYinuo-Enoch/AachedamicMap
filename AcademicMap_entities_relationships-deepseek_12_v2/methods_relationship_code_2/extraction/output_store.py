"""Resolve and manage the fixed per-paper extraction output files."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunOutputPaths:
    keywords: Path
    keywords_raw: Path
    relationships: Path
    structured_relationships: Path
    progress: Path
    log: Path
    llm_raw: Path
    parse_diagnostics: Path

    @classmethod
    def from_run_dir(cls, run_dir: Path) -> "RunOutputPaths":
        return cls(
            keywords=run_dir / "keywords.txt",
            keywords_raw=run_dir / "keywords_raw.txt",
            relationships=run_dir / "relationships.txt",
            structured_relationships=run_dir / "relationships_structured.json",
            progress=run_dir / "progress.json",
            log=run_dir / "extract_errors.log",
            llm_raw=run_dir / "llm_raw_response.txt",
            parse_diagnostics=run_dir / "parse_diagnostics.txt",
        )


def allocate_next_run_dir(base_dir: Path, output_root: str) -> Path:
    out_root = base_dir / output_root
    out_root.mkdir(parents=True, exist_ok=True)
    max_n = 0
    for path in out_root.iterdir():
        if path.is_dir() and path.name.isdigit():
            try:
                max_n = max(max_n, int(path.name))
            except ValueError:
                pass
    run_dir = out_root / str(max_n + 1)
    run_dir.mkdir(parents=False)
    return run_dir


def replace_file_handler(
    logger: logging.Logger,
    formatter: logging.Formatter,
    log_path: Path,
) -> None:
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.WARNING)
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def load_progress(path: str | Path) -> dict[str, Any]:
    progress_path = Path(path)
    if progress_path.exists():
        return json.loads(progress_path.read_text(encoding="utf-8"))
    return {
        "completed_indices": [],
        "all_keywords": {},
        "all_relationships": [],
        "all_structured_relationships": [],
        "rejected_relationships": [],
    }


def save_progress(path: str | Path, progress: dict[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(progress, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
