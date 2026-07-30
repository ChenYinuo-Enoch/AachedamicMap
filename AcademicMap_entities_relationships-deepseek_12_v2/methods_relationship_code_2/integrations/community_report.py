"""Step 2.6: generate Chinese reports for graph communities.

The module consumes Step 2/2.5 outputs:
- ``keywords_global.txt`` for entity names and ontology types
- ``relationships.txt`` for normalized relationship statements
- ``communities.json`` for community membership and hierarchy

It writes ``community_reports.json``. Reports are additive metadata for
communities; they do not modify extracted entities or relationships.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
import time
import urllib.request
from io import StringIO
from pathlib import Path
from typing import Any

from . import neo4j_export
from ..resources import resource_path

OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_API_KEY = "ollama"
MODEL_NAME = "qwen3.6"

PROMPT_FILE = "community_report_prompt.txt"
OUTPUT_FILE = "community_reports.json"

MAX_RETRIES = 7
RETRY_BASE_DELAY = 2.0
RETRY_MAX_DELAY = 60.0
RETRY_JITTER = True
REQUEST_TIMEOUT = 300
LLM_NUM_CTX = 32768
LLM_MAX_TOKENS_REPORT = 4096

DEFAULT_CONFIG: dict[str, Any] = {
    "model": MODEL_NAME,
    "prompt_file": PROMPT_FILE,
    "min_community_size": 1,
    "report_levels": None,
    "max_retries": MAX_RETRIES,
    "request_timeout": REQUEST_TIMEOUT,
}


def _prompt_path() -> Path:
    return resource_path(PROMPT_FILE)


def load_prompt(prompt_path: Path | str | None = None) -> str:
    path = Path(prompt_path).expanduser().resolve() if prompt_path else _prompt_path()
    if not path.is_file():
        raise FileNotFoundError(f"missing community report prompt: {path}")
    return path.read_text(encoding="utf-8")


def _csv_lines(rows: list[list[Any]]) -> str:
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerows(rows)
    return stream.getvalue().rstrip("\n")


def _load_communities(step2_dir: Path) -> dict:
    path = step2_dir / "communities.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing communities file: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_relationship_records(step2_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rel_path = step2_dir / "relationships.txt"
    if not rel_path.is_file():
        raise FileNotFoundError(f"missing relationships file: {rel_path}")

    verb_patterns = neo4j_export._compile_verb_patterns(
        neo4j_export._load_verb_phrases_and_keys()
    )
    records: list[dict[str, Any]] = []
    unparsed: list[str] = []

    with open(rel_path, encoding="utf-8") as f:
        for idx, raw in enumerate(f):
            statement = raw.strip()
            if not statement:
                continue
            parsed = neo4j_export.parse_relationship_line(statement, verb_patterns)
            if not parsed:
                unparsed.append(statement)
                continue
            source, rel_key, target = parsed
            records.append({
                "id": idx,
                "source": source,
                "relation": rel_key.replace("_", " "),
                "target": target,
                "statement": statement,
            })

    return records, unparsed


def _internal_relationships(
    community_entities: set[str],
    relationship_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out = [
        rec for rec in relationship_records
        if rec["source"] in community_entities and rec["target"] in community_entities
    ]
    out.sort(key=lambda r: (str(r["source"]).lower(), str(r["relation"]), str(r["target"]).lower()))
    return out


def _hub_entities(
    community_entities: set[str],
    internal_rels: list[dict[str, Any]],
    *,
    limit: int = 5,
) -> list[str]:
    degree = {entity: 0 for entity in community_entities}
    for rec in internal_rels:
        degree[rec["source"]] = degree.get(rec["source"], 0) + 1
        degree[rec["target"]] = degree.get(rec["target"], 0) + 1
    ranked = sorted(degree.items(), key=lambda x: (-x[1], x[0].lower()))
    return [entity for entity, count in ranked[:limit] if count > 0]


def build_community_user_message(
    community: dict[str, Any],
    entity_types: dict[str, str],
    relationship_records: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Build the user message for a single community report."""
    entities = sorted(str(e) for e in (community.get("entity_ids") or []))
    entity_set = set(entities)
    internal_rels = _internal_relationships(entity_set, relationship_records)
    hubs = _hub_entities(entity_set, internal_rels)

    entity_rows: list[list[Any]] = [["id", "entity", "type"]]
    for idx, entity in enumerate(entities):
        entity_rows.append([idx, entity, entity_types.get(entity, "")])

    rel_rows: list[list[Any]] = [["id", "source", "relation", "target", "statement"]]
    for idx, rec in enumerate(internal_rels):
        rel_rows.append([
            idx,
            rec["source"],
            rec["relation"],
            rec["target"],
            rec["statement"],
        ])

    message = (
        "请为以下社区撰写报告。\n\n"
        f"Community: {community.get('community_key')} "
        f"(level={community.get('level')}, size={community.get('size', len(entities))})\n\n"
        "Entities\n"
        f"{_csv_lines(entity_rows)}\n\n"
        "Relationships\n"
        f"{_csv_lines(rel_rows)}\n\n"
        "Hub entities (by internal degree): "
        f"{', '.join(hubs) if hubs else '(none)'}\n"
        f"Internal relationship count: {len(internal_rels)}"
    )
    meta = {
        "input_entity_count": len(entities),
        "input_relationship_count": len(internal_rels),
        "hub_entities": hubs,
    }
    return message, meta


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = _strip_thinking(text)
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    start = cleaned.find("{")
    if start < 0:
        raise ValueError("JSON 解析失败：未找到对象起始符")

    depth = 0
    in_string = False
    escape = False
    for pos in range(start, len(cleaned)):
        ch = cleaned[pos]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start:pos + 1]
                return json.loads(candidate)

    raise ValueError("JSON 解析失败：对象未闭合")


def parse_report_response(raw_output: str) -> dict[str, Any]:
    doc = _extract_json_object(raw_output)
    required = ["title", "summary", "rating", "rating_explanation", "findings"]
    missing = [key for key in required if key not in doc]
    if missing:
        raise ValueError(f"JSON 缺少字段: {', '.join(missing)}")

    try:
        rating = float(doc["rating"])
    except (TypeError, ValueError) as e:
        raise ValueError("rating 必须是数字") from e
    doc["rating"] = max(0.0, min(10.0, rating))

    if not isinstance(doc["findings"], list):
        raise ValueError("findings 必须是数组")

    findings: list[dict[str, str]] = []
    for item in doc["findings"]:
        if not isinstance(item, dict):
            continue
        summary = str(item.get("summary", "")).strip()
        explanation = str(item.get("explanation", "")).strip()
        if summary and explanation:
            findings.append({"summary": summary, "explanation": explanation})
    if not findings:
        raise ValueError("findings 为空或格式无效")
    doc["findings"] = findings

    doc["title"] = str(doc["title"]).strip()
    doc["summary"] = str(doc["summary"]).strip()
    doc["rating_explanation"] = str(doc["rating_explanation"]).strip()
    if not doc["title"] or not doc["summary"] or not doc["rating_explanation"]:
        raise ValueError("title/summary/rating_explanation 不能为空")

    return doc


def _extract_message_text(message) -> str:
    text = message.content or ""
    if not text.strip():
        for attr in ("reasoning", "reasoning_content", "thinking"):
            alt = getattr(message, attr, None)
            if isinstance(alt, str) and alt.strip():
                text = alt
                break
    return _strip_thinking(text)


def _clear_model_cache() -> None:
    try:
        payload = json.dumps({"model": MODEL_NAME, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=min(30, max(1, REQUEST_TIMEOUT))):
            pass
    except Exception:
        pass


def call_llm(prompt_template: str, user_message: str) -> str:
    try:
        from openai import OpenAI
        import httpx
    except ImportError as e:
        raise RuntimeError("缺少 openai/httpx 库，请先执行：pip install openai httpx") from e

    if "{input_text}" in prompt_template:
        full_prompt = prompt_template.replace("{input_text}", user_message)
    else:
        full_prompt = f"{prompt_template.rstrip()}\n\n# 真实输入\n\n{user_message}"

    client = OpenAI(
        base_url=OLLAMA_BASE_URL,
        api_key=OLLAMA_API_KEY,
        http_client=httpx.Client(trust_env=False),
    )
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "user", "content": full_prompt},
                ],
                temperature=0,
                top_p=1,
                seed=42,
                extra_body={"top_k": 1, "num_ctx": LLM_NUM_CTX},
                max_tokens=LLM_MAX_TOKENS_REPORT,
                timeout=REQUEST_TIMEOUT,
            )
            return _extract_message_text(response.choices[0].message)
        except Exception as e:
            base = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            jitter = random.uniform(0, 1) if RETRY_JITTER else 0
            delay = min(base + jitter, RETRY_MAX_DELAY)
            print(
                f"\n  [community_report 重试 {attempt}/{MAX_RETRIES}] "
                f"调用失败: {e}，{delay:.1f}s 后重试",
                flush=True,
            )
            if attempt < MAX_RETRIES:
                time.sleep(delay)
            else:
                return ""
    return ""


def _should_report(community: dict[str, Any], config: dict[str, Any]) -> bool:
    if int(community.get("size", len(community.get("entity_ids") or []))) < int(config["min_community_size"]):
        return False
    levels = config.get("report_levels")
    if levels is None:
        return True
    return int(community.get("level", -1)) in {int(level) for level in levels}


def run_community_reports(
    step2_dir: Path | str,
    *,
    prompt_path: Path | str | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Generate reports for communities in a Step 2 output directory."""
    step2 = Path(step2_dir).expanduser().resolve()
    run_config = dict(DEFAULT_CONFIG)
    if config:
        run_config.update(config)

    kw_path = step2 / "keywords_global.txt"
    entity_types = neo4j_export.parse_keywords_global(kw_path)
    communities_doc = _load_communities(step2)
    relationship_records, unparsed = _load_relationship_records(step2)
    prompt = load_prompt(prompt_path)

    communities = sorted(
        communities_doc.get("communities") or [],
        key=lambda c: (-int(c.get("level", 0)), int(c.get("community_id", 0))),
    )
    reports: list[dict[str, Any]] = []
    stats = {
        "total": len(communities),
        "attempted": 0,
        "ok": 0,
        "skipped": 0,
        "error": 0,
    }

    _clear_model_cache()

    for community in communities:
        if not _should_report(community, run_config):
            stats["skipped"] += 1
            reports.append({
                "community_key": community.get("community_key"),
                "level": community.get("level"),
                "community_id": community.get("community_id"),
                "status": "skipped",
                "reason": "filtered by min_community_size or report_levels",
            })
            continue

        stats["attempted"] += 1
        user_message, meta = build_community_user_message(
            community,
            entity_types,
            relationship_records,
        )
        raw = call_llm(prompt, user_message)
        base = {
            "community_key": community.get("community_key"),
            "level": community.get("level"),
            "community_id": community.get("community_id"),
            **meta,
        }
        try:
            parsed = parse_report_response(raw)
        except Exception as e:
            stats["error"] += 1
            reports.append({
                **base,
                "status": "error",
                "error": str(e),
                "raw_preview": (raw or "")[:1000],
            })
            continue

        stats["ok"] += 1
        reports.append({
            **base,
            "status": "ok",
            "title": parsed["title"],
            "summary": parsed["summary"],
            "rating": parsed["rating"],
            "rating_explanation": parsed["rating_explanation"],
            "findings": parsed["findings"],
            "full_content_json": json.dumps(parsed, ensure_ascii=False),
        })

    out = {
        "config": run_config,
        "stats": {
            **stats,
            "unparsed_relationships": len(unparsed),
        },
        "reports": reports,
    }

    out_path = step2 / OUTPUT_FILE
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(
        f"[community_report] 已生成 {out_path}："
        f"ok={stats['ok']} error={stats['error']} skipped={stats['skipped']}",
        flush=True,
    )
    return out_path


def main() -> None:
    if len(sys.argv) < 2:
        print(
            "用法：python community_report.py <step2_output_dir> [prompt.txt]\n"
            "示例：python community_report.py ./new",
            flush=True,
        )
        sys.exit(1)
    prompt = sys.argv[2] if len(sys.argv) > 2 else None
    run_community_reports(sys.argv[1], prompt_path=prompt)


if __name__ == "__main__":
    main()
