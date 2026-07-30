import json
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import requests
from tqdm import tqdm

TOKEN_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
REQUEST_USAGE = {
    "logical_requests": 0,
    "http_attempts": 0,
    "successful_requests": 0,
    "retries": 0,
    "failures": 0,
    "cache_hits": 0,
}


def record_token_usage(response) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    for key in TOKEN_USAGE:
        TOKEN_USAGE[key] += int(getattr(usage, key, 0) or 0)


def metrics_snapshot() -> Dict[str, int]:
    return {**REQUEST_USAGE, **TOKEN_USAGE}


def metrics_delta(after: Dict[str, int], before: Dict[str, int]) -> Dict[str, int]:
    return {
        key: max(0, int(after.get(key, 0)) - int(before.get(key, 0)))
        for key in set(after) | set(before)
    }


def format_token_usage(prefix: str = "Token usage") -> str:
    return (
        f"{prefix}: prompt={TOKEN_USAGE['prompt_tokens']}, "
        f"completion={TOKEN_USAGE['completion_tokens']}, "
        f"total={TOKEN_USAGE['total_tokens']}"
    )

METHOD_TYPES = {"transformer", "diffusion", "cnn", "mllm", "agent-based", "graph", "optimization", "other"}

PROMPT_TEMPLATE = """You are an academic research information extraction assistant.

Extract the following fields from the given paper title and abstract:
- task: one main research problem
- method_type: must be one of transformer, diffusion, cnn, mllm, agent-based, graph, optimization, other
- core_technique: short representative technique phrase
- techniques: array of concrete techniques or model names
- dataset: array of concrete dataset names, no generic words
- domain: short technical domain
- research_topic: broad research topic candidate suitable for a top-level taxonomy
- research_field: field / sub-area / application direction
- method_family: mainstream, representative method paradigm or approach family
- method_design: specific but reusable design, module, or optimization idea
- application_scenario: short application scenario phrase

Rules:
1) Return strictly one JSON object.
2) No markdown, no explanation text.
3) Keep values concise and canonical.
4) If uncertain, still infer the most likely labels from title + abstract.
5) For dataset, return [] when not clearly mentioned.
6) research_topic should be broad, such as machine learning / large models / AI for science / computer vision / robotics.
7) research_field should be narrower than research_topic.
8) method_family must be a mainstream top-conference style method category, not a paper-specific invention name.
9) Prefer established families such as Transformers, Diffusion Models, Vision-Language Models, Multimodal Foundation Models, Gaussian Splatting, State Space Models, Graph Neural Networks, Contrastive Learning, Self-Supervised Learning, Reinforcement Learning, Optimization-Based Methods, Generative Models, Representation Learning, Detection/Segmentation Architectures, or similarly recognized families when appropriate.
10) Do not create a narrow method_family from a single paper's module name. Put paper-specific novelty in method_design instead.
11) method_design should still be concise, but group synonymous designs under reusable labels rather than copying long method names.

Output schema:
{{
  "task": "...",
  "method_type": "...",
  "core_technique": "...",
  "techniques": ["..."],
  "dataset": ["..."],
  "domain": "...",
  "research_topic": "...",
  "research_field": "...",
  "method_family": "...",
  "method_design": "...",
  "application_scenario": "..."
}}

Paper:
Title: {title}
Abstract: {abstract}
"""


@dataclass
class OllamaConfig:
    model: str = "llama3.1"
    base_url: str = "http://localhost:11434"
    timeout: int = 240


@dataclass
class OpenAIConfig:
    model: str = "deepseek-v4-pro"
    timeout: int = 240
    api_key: Optional[str] = None
    base_url: Optional[str] = None


def _extract_first_json_object(raw_text: str) -> Optional[Dict]:
    raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    start = raw_text.find("{")
    if start == -1:
        return None

    depth = 0
    for i in range(start, len(raw_text)):
        ch = raw_text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = raw_text[start : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return None
    return None


def _normalize_method_type(value: str) -> str:
    v = (value or "").strip().lower()
    if v in METHOD_TYPES:
        return v

    alias_map = {
        "convnet": "cnn",
        "convolutional neural network": "cnn",
        "state space model": "transformer",
        "state space models": "transformer",
        "mamba": "transformer",
        "multimodal llm": "mllm",
        "multi-modal llm": "mllm",
        "vision language model": "mllm",
        "vision-language model": "mllm",
        "vision-language models": "mllm",
        "graph neural network": "graph",
        "graph neural networks": "graph",
        "gnn": "graph",
        "agent": "agent-based",
        "reinforcement learning": "optimization",
    }
    return alias_map.get(v, "other")


def _normalize_text_value(value: str, fallback: str) -> str:
    cleaned = str(value or "").strip()
    low = cleaned.lower()
    if not cleaned or low in {"unknown", "n/a", "none", "null", "?", "???", "tbd"}:
        return fallback
    return cleaned


def _to_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        arr = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
                arr = parsed if isinstance(parsed, list) else [stripped]
            except json.JSONDecodeError:
                arr = re.split(r"[|,;]", stripped)
        else:
            arr = re.split(r"[|,;]", stripped)
    else:
        arr = [value]

    cleaned: List[str] = []
    banned = {
        "unknown",
        "none",
        "n/a",
        "multiple datasets",
        "various datasets",
        "benchmark datasets",
        "several datasets",
        "different datasets",
        "public benchmarks",
        "not specified",
        "dataset1",
        "dataset2",
        "dataset3",
        "dataset4",
        "others",
        "other",
        "???",
    }
    for x in arr:
        s = str(x).strip()
        if s and s.lower() not in banned:
            cleaned.append(s)
    return sorted(set(cleaned))


def _normalize_techniques(value, fallback_core: str) -> List[str]:
    techniques = _to_list(value)
    if not techniques and fallback_core:
        techniques = _to_list(fallback_core)
    return techniques


def validate_extraction(payload: Dict) -> Dict:
    core_technique = _normalize_text_value(payload.get("core_technique", ""), "unknown")
    return {
        "task": _normalize_text_value(payload.get("task", ""), "unknown"),
        "method_type": _normalize_method_type(str(payload.get("method_type", "other"))),
        "core_technique": core_technique,
        "techniques": _normalize_techniques(payload.get("techniques", []), core_technique),
        "dataset": _to_list(payload.get("dataset", [])),
        "domain": _normalize_text_value(payload.get("domain", ""), "general"),
        "research_topic": _normalize_text_value(payload.get("research_topic", ""), "other ai research"),
        "research_field": _normalize_text_value(payload.get("research_field", ""), "general field"),
        "method_family": _normalize_text_value(payload.get("method_family", ""), "general method"),
        "method_design": _normalize_text_value(payload.get("method_design", ""), core_technique),
        "application_scenario": _normalize_text_value(payload.get("application_scenario", ""), "general scenario"),
    }


def _query_ollama_json(prompt: str, config: OllamaConfig, system_prompt: Optional[str] = None) -> Dict:
    url = f"{config.base_url.rstrip('/')}/api/generate"
    final_prompt = prompt if not system_prompt else f"{system_prompt}\n\n{prompt}"
    resp = requests.post(
        url,
        json={
            "model": config.model,
            "prompt": final_prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        },
        timeout=config.timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    raw = payload.get("response", "")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return _extract_first_json_object(raw) or {}


def _query_openai_json(
    prompt: str,
    config: OpenAIConfig,
    system_prompt: str,
    *,
    logical_request: bool = True,
    retry: bool = False,
) -> Dict:
    try:
        from openai import OpenAI
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("openai package is not installed. Run: pip install openai") from exc

    if not config.api_key:
        raise ValueError("OpenAI API key is missing. Set api_key in config/llm_config.json or OPENAI_API_KEY.")

    client = OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=config.timeout,
    )
    if logical_request:
        REQUEST_USAGE["logical_requests"] += 1
    REQUEST_USAGE["http_attempts"] += 1
    if retry:
        REQUEST_USAGE["retries"] += 1
    try:
        resp = client.chat.completions.create(
            model=config.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        )
    except Exception:
        raise
    record_token_usage(resp)
    REQUEST_USAGE["successful_requests"] += 1
    raw = (resp.choices[0].message.content or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return _extract_first_json_object(raw) or {}


def query_json(prompt: str, provider: str, config, system_prompt: str) -> Dict:
    p = provider.strip().lower()
    if p == "ollama":
        return _query_ollama_json(prompt=prompt, config=config, system_prompt=system_prompt)
    if p == "openai":
        try:
            return _query_openai_json(prompt=prompt, config=config, system_prompt=system_prompt)
        except Exception:
            REQUEST_USAGE["failures"] += 1
            raise
    raise ValueError(f"Unsupported provider: {provider}")


def query_ollama_structured(title: str, abstract: str, config: OllamaConfig) -> Dict:
    prompt = PROMPT_TEMPLATE.format(title=title, abstract=abstract)
    parsed = _query_ollama_json(
        prompt=prompt,
        config=config,
        system_prompt="You extract fields from papers and return exactly one JSON object.",
    )
    return validate_extraction(parsed)


def query_openai_structured(
    title: str,
    abstract: str,
    config: OpenAIConfig,
    *,
    logical_request: bool = True,
    retry: bool = False,
) -> Dict:
    prompt = PROMPT_TEMPLATE.format(title=title, abstract=abstract)
    parsed = _query_openai_json(
        prompt=prompt,
        config=config,
        system_prompt="You extract fields from papers and return exactly one JSON object.",
        logical_request=logical_request,
        retry=retry,
    )
    return validate_extraction(parsed)


def query_structured(title: str, abstract: str, provider: str, config, max_retries: int = 2) -> Dict:
    p = provider.strip().lower()
    err: Optional[Exception] = None
    if p == "openai":
        REQUEST_USAGE["logical_requests"] += 1
    for attempt in range(max_retries + 1):
        try:
            if p == "ollama":
                return query_ollama_structured(title=title, abstract=abstract, config=config)
            if p == "openai":
                return query_openai_structured(
                    title=title,
                    abstract=abstract,
                    config=config,
                    logical_request=False,
                    retry=attempt > 0,
                )
            raise ValueError(f"Unsupported provider: {provider}")
        except Exception as exc:  # noqa: BLE001
            err = exc
            if attempt >= max_retries:
                if p == "openai":
                    REQUEST_USAGE["failures"] += 1
                break
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"Extraction failed after retries: {title}") from err


REQUIRED_EXTRACTION_FIELDS = {
    "task",
    "method_type",
    "core_technique",
    "techniques",
    "dataset",
    "domain",
    "research_topic",
    "research_field",
    "method_family",
    "method_design",
    "application_scenario",
}


def _has_required_fields(record: Dict) -> bool:
    return REQUIRED_EXTRACTION_FIELDS.issubset(set(record.keys()))


def extract_structured_records(
    papers: List[Dict],
    provider: str,
    config,
    existing: Optional[Dict[str, Dict]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> List[Dict]:
    existing = existing or {}
    results: List[Dict] = []

    for completed, paper in enumerate(tqdm(papers, desc="Extracting papers"), start=1):
        paper_id = paper["paper_id"]
        cached = existing.get(paper_id)
        if cached and _has_required_fields(cached):
            results.append(cached)
            if progress_callback:
                progress_callback(completed, len(papers))
            continue

        extracted = query_structured(
            title=paper["title"],
            abstract=paper["abstract"],
            provider=provider,
            config=config,
        )

        result = {
            "paper_id": paper_id,
            "year": int(paper["year"]),
            "title": paper["title"],
            "abstract": paper["abstract"],
            "url": paper.get("url", ""),
            "source_file": paper.get("source_file", ""),
            **extracted,
        }
        results.append(result)
        if progress_callback:
            progress_callback(completed, len(papers))

    return results
