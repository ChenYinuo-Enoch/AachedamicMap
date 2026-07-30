"""Project paths and shared LLM configuration."""

from __future__ import annotations

import json
import os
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
DEFAULT_CONSTRAINT_CONFIG = (
    METHODS_DIR / "kg_constraints" / "constraint_config.yaml"
)


def _add_methods_to_path() -> None:
    methods = str(METHODS_DIR)
    if methods not in sys.path:
        sys.path.insert(0, methods)


def _add_academic_to_path() -> None:
    academic = str(ACADEMIC_DIR)
    if academic not in sys.path:
        sys.path.insert(0, academic)


def _load_key_value_file(path: Path) -> dict[str, str]:
    """Deprecated compatibility shim; V2 never reads credentials from files."""
    del path
    return {}


def _normalize_openai_base_url(provider: str, base_url: str | None) -> str | None:
    value = str(base_url or "").strip()
    if not value:
        return None
    if provider == "ollama" and not value.rstrip("/").endswith("/v1"):
        return value.rstrip("/") + "/v1"
    return value


def _normalize_embedding_base_url(value: str | None) -> str | None:
    base_url = str(value or "").strip()
    if not base_url:
        return None
    if "localhost:11434" in base_url or "127.0.0.1:11434" in base_url:
        if not base_url.rstrip("/").endswith("/v1"):
            return base_url.rstrip("/") + "/v1"
    return base_url


def load_academic_llm_settings(config_path: Path) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if not isinstance(cfg, dict):
        raise ValueError(f"LLM config must be a JSON object: {config_path}")

    provider = str(cfg.get("provider") or "openai").strip().lower()
    model = str(cfg.get("model") or "deepseek-v4-pro").strip()
    timeout = int(cfg.get("timeout") or 240)
    forbidden = {
        key: str(cfg.get(key) or "").strip()
        for key in ("api_key", "api_key_file", "embedding_api_key")
        if str(cfg.get(key) or "").strip()
    }
    if forbidden:
        raise ValueError(
            "V2 credentials must come from environment variables; remove: "
            + ", ".join(sorted(forbidden))
        )
    api_key_env = str(cfg.get("api_key_env") or "OPENAI_API_KEY").strip()
    base_url_env = str(cfg.get("base_url_env") or "OPENAI_BASE_URL").strip()
    embedding_api_key_env = str(
        cfg.get("embedding_api_key_env") or "EMBEDDING_API_KEY"
    ).strip()
    embedding_base_url_env = str(
        cfg.get("embedding_base_url_env") or "EMBEDDING_BASE_URL"
    ).strip()
    api_key = os.environ.get(api_key_env, "").strip()
    base_url = os.environ.get(base_url_env, "").strip()
    embedding_api_key = os.environ.get(embedding_api_key_env, "").strip()
    embedding_base_url = os.environ.get(embedding_base_url_env, "").strip()

    if provider == "ollama" and not api_key:
        api_key = "ollama"
    if not embedding_api_key:
        embedding_api_key = "ollama"

    return {
        "provider": provider,
        "model": model,
        "embedding_model": str(cfg.get("embedding_model") or "mxbai-embed-large").strip(),
        "api_key": api_key,
        "base_url": _normalize_openai_base_url(provider, base_url),
        "embedding_api_key": embedding_api_key,
        "embedding_base_url": _normalize_embedding_base_url(
            embedding_base_url or "http://localhost:11434/v1"
        ),
        "timeout": timeout,
        "credential_sources": {
            "api_key": api_key_env,
            "base_url": base_url_env,
            "embedding_api_key": embedding_api_key_env,
            "embedding_base_url": embedding_base_url_env,
        },
    }


def apply_methods_llm_settings(settings: dict[str, Any]) -> None:
    """Inject AcademicMap LLM settings into methods_relationship modules.

    This changes only model configuration. Prompts, ontologies, extraction,
    relationship parsing, and synonym decision logic remain untouched.
    """
    _add_methods_to_path()
    import entities_synonym  # type: ignore
    import single  # type: ignore
    import synonym_detector  # type: ignore

    model = settings["model"]
    embedding_model = settings["embedding_model"]
    api_key = settings.get("api_key") or "ollama"
    base_url = settings.get("base_url")
    embedding_api_key = settings.get("embedding_api_key") or "ollama"
    embedding_base_url = settings.get("embedding_base_url")
    timeout = int(settings.get("timeout") or 240)

    single.MODEL_NAME = model
    single.OLLAMA_API_KEY = api_key
    single.OLLAMA_BASE_URL = base_url
    single.REQUEST_TIMEOUT = timeout

    entities_synonym.MODEL_NAME = model
    entities_synonym.OLLAMA_API_KEY = api_key
    entities_synonym.OLLAMA_BASE_URL = base_url
    entities_synonym.EMBEDDING_API_KEY = embedding_api_key
    entities_synonym.EMBEDDING_BASE_URL = embedding_base_url
    entities_synonym.REQUEST_TIMEOUT = timeout
    entities_synonym.EMBEDDING_MODEL_NAME = embedding_model

    cache_path = str(settings.get("synonym_cache") or "").strip()
    cache_mode = str(settings.get("synonym_cache_mode") or "use")
    if not cache_path and cache_mode != "off":
        cache_mode = "off"
    synonym_detector.configure(
        model_name=model,
        embedding_model_name=embedding_model,
        request_timeout=timeout,
        chat_base_url=base_url,
        chat_api_key=api_key,
        pair_concurrency_min=int(settings.get("pair_concurrency_min") or 4),
        pair_concurrency_max=int(settings.get("pair_concurrency_max") or 8),
        cache_path=cache_path or None,
        cache_mode=cache_mode,
    )
