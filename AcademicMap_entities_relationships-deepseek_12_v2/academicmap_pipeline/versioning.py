from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_VERSION = "0.12.0-v2"
PIPELINE_VERSION = "precision-first-v2"
ENTITY_RESOLUTION_VERSION = "precision-first-v2"
RELATION_EVIDENCE_VERSION = "evidence-span-v1"
WEB_VERSION = "modular-web-v2"
_DIRECT_DEPENDENCIES = (
    "PyYAML", "httpx", "openai", "numpy", "pandas", "scikit-learn",
    "networkx", "requests", "tqdm", "matplotlib", "Flask",
    "python-igraph", "leidenalg", "neo4j",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def _git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _dependency_fingerprint() -> tuple[str, dict[str, str]]:
    versions: dict[str, str] = {}
    for name in _DIRECT_DEPENDENCIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "NOT_INSTALLED"
    raw = json.dumps(versions, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), versions


def build_release_manifest(
    project_root: str | Path,
    *,
    config_path: str | Path,
    model_name: str,
    embedding_model_name: str,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    methods = root / "methods_relationship_code_2"
    ontology_digest = hashlib.sha256()
    for resource in (methods / "resources" / "ontology_entities.yaml", methods / "resources" / "ontology_relations.yaml"):
        ontology_digest.update(resource.read_bytes())
    dependency_fingerprint, dependencies = _dependency_fingerprint()
    return {
        "git_commit": _git_commit(root),
        "project_version": PROJECT_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "entity_resolution_version": ENTITY_RESOLUTION_VERSION,
        "relation_evidence_version": RELATION_EVIDENCE_VERSION,
        "web_version": WEB_VERSION,
        "config_sha256": _sha256(Path(config_path).resolve()),
        "ontology_sha256": ontology_digest.hexdigest(),
        "prompt_sha256": _sha256(methods / "resources" / "single_extraction_prompt.txt"),
        "python_version": platform.python_version(),
        "dependency_fingerprint": dependency_fingerprint,
        "dependency_versions": dependencies,
        "model_name": str(model_name or ""),
        "embedding_model_name": str(embedding_model_name or ""),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_release_manifest(
    output_path: str | Path,
    project_root: str | Path,
    *,
    config_path: str | Path,
    model_name: str,
    embedding_model_name: str,
) -> dict[str, Any]:
    payload = build_release_manifest(
        project_root,
        config_path=config_path,
        model_name=model_name,
        embedding_model_name=embedding_model_name,
    )
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload
