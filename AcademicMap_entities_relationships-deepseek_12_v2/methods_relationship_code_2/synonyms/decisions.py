

import hashlib
import logging
import math
import random
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable

import yaml

from ..resources import resource_path
from ..shared.request_metrics import (
    clean_reasoning_output,
    metrics_snapshot,
    record_cache_hits,
    record_http_attempt,
    record_logical_request,
    record_request_failure,
    record_request_success,
    record_token_usage,
)
from .cache import SynonymDecisionCache, decision_key

from .candidates import build_auto_same_results, build_similarity_pairs
from .merge import _canonical_sort_key, build_synonym_map_from_groups, choose_canonical_name

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("缺少 openai 库，请先执行：pip install openai")

logger = logging.getLogger("extract")

# ── 配置（由调用方通过 configure() 注入） ─────────────────────────────────────

_MODEL_NAME: str = "deepseek-v4-pro"
_EMBEDDING_MODEL_NAME: str = "mxbai-embed-large"
_MAX_RETRIES: int = 7
_RETRY_BASE_DELAY: float = 2.0
_RETRY_MAX_DELAY: float = 60.0
_RETRY_JITTER: bool = True
_REQUEST_TIMEOUT: int = 300
_CHAT_BASE_URL: str | None = None
_CHAT_API_KEY: str = ""
_PAIR_CONCURRENCY_MIN: int = 4
_PAIR_CONCURRENCY_MAX: int = 8
_CACHE_PATH: str | None = None
_CACHE_MODE: str = "off"
_PROGRESS_CALLBACK: Callable[[dict[str, int]], None] | None = None
_DECISION_CACHE: SynonymDecisionCache | None = None
_RUN_DECISIONS: dict[str, dict] = {}
_THREAD_LOCAL = threading.local()

_RULES_FILE: Path = resource_path("synonym_decision_rules.yaml")
_rules_cache: dict | None = None


def configure(
    model_name: str | None = None,
    embedding_model_name: str | None = None,
    max_retries: int | None = None,
    retry_base_delay: float | None = None,
    retry_max_delay: float | None = None,
    retry_jitter: bool | None = None,
    request_timeout: int | None = None,
    chat_base_url: str | None = None,
    chat_api_key: str | None = None,
    pair_concurrency_min: int | None = None,
    pair_concurrency_max: int | None = None,
    cache_path: str | None = None,
    cache_mode: str | None = None,
    progress_callback: Callable[[dict[str, int]], None] | None = None,
) -> None:
    """由调用方（entities_synonym.py）在启动时同步配置项。"""
    global _MODEL_NAME, _EMBEDDING_MODEL_NAME, _MAX_RETRIES, _RETRY_BASE_DELAY, _RETRY_MAX_DELAY
    global _RETRY_JITTER, _REQUEST_TIMEOUT, _CHAT_BASE_URL, _CHAT_API_KEY
    global _PAIR_CONCURRENCY_MIN, _PAIR_CONCURRENCY_MAX, _CACHE_PATH, _CACHE_MODE
    global _PROGRESS_CALLBACK, _DECISION_CACHE
    if model_name is not None:
        _MODEL_NAME = model_name
    if embedding_model_name is not None:
        _EMBEDDING_MODEL_NAME = embedding_model_name
    if max_retries is not None:
        _MAX_RETRIES = max_retries
    if retry_base_delay is not None:
        _RETRY_BASE_DELAY = retry_base_delay
    if retry_max_delay is not None:
        _RETRY_MAX_DELAY = retry_max_delay
    if retry_jitter is not None:
        _RETRY_JITTER = retry_jitter
    if request_timeout is not None:
        _REQUEST_TIMEOUT = request_timeout
    if chat_base_url is not None:
        _CHAT_BASE_URL = chat_base_url
    if chat_api_key is not None:
        _CHAT_API_KEY = chat_api_key
    if pair_concurrency_min is not None:
        _PAIR_CONCURRENCY_MIN = max(1, int(pair_concurrency_min))
    if pair_concurrency_max is not None:
        _PAIR_CONCURRENCY_MAX = max(_PAIR_CONCURRENCY_MIN, int(pair_concurrency_max))
    if progress_callback is not None:
        _PROGRESS_CALLBACK = progress_callback
    target_mode = cache_mode if cache_mode is not None else _CACHE_MODE
    target_path = cache_path if cache_path is not None else _CACHE_PATH
    if target_mode not in {"use", "refresh", "off"}:
        raise ValueError(f"Unsupported synonym cache mode: {target_mode}")
    if target_mode != _CACHE_MODE or target_path != _CACHE_PATH or _DECISION_CACHE is None:
        if _DECISION_CACHE is not None:
            _DECISION_CACHE.close()
        _CACHE_MODE = target_mode
        _CACHE_PATH = target_path
        _DECISION_CACHE = SynonymDecisionCache(target_path, target_mode)


def clear_runtime_decisions() -> None:
    _RUN_DECISIONS.clear()


def set_progress_callback(callback: Callable[[dict[str, int]], None] | None) -> None:
    global _PROGRESS_CALLBACK
    _PROGRESS_CALLBACK = callback


def _thread_client(fallback: OpenAI) -> OpenAI:
    if not _CHAT_BASE_URL or not _CHAT_API_KEY:
        return fallback
    client = getattr(_THREAD_LOCAL, "client", None)
    if client is None:
        client = OpenAI(base_url=_CHAT_BASE_URL, api_key=_CHAT_API_KEY, timeout=_REQUEST_TIMEOUT)
        _THREAD_LOCAL.client = client
    return client


def _load_rules() -> dict:
    """加载并缓存 synonym_decision_rules.yaml。"""
    global _rules_cache
    if _rules_cache is None:
        with open(_RULES_FILE, "r", encoding="utf-8") as f:
            _rules_cache = yaml.safe_load(f)
    return _rules_cache


# ── Step 1：embedding ─────────────────────────────────────────────────────────

def get_entity_embeddings(client: OpenAI, entities: list[str]) -> dict[str, list[float]]:
    """给一批实体名生成 embedding 向量。

    Args:
        client: OpenAI 客户端（连接 Ollama 的 OpenAI 兼容接口）。
        entities: 实体名列表。

    Returns:
        {实体名: 向量} 字典。
    """
    cleaned = [entity.strip() for entity in entities if entity.strip()]
    if not cleaned:
        return {}

    unique_entities = list(dict.fromkeys(cleaned))
    record_logical_request()
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            record_http_attempt(retry=attempt > 1)
            response = client.embeddings.create(
                model=_EMBEDDING_MODEL_NAME,
                input=unique_entities,
                timeout=_REQUEST_TIMEOUT,
            )
            embeddings = {
                item_text: item.embedding
                for item_text, item in zip(unique_entities, response.data)
            }
            if len(embeddings) != len(unique_entities):
                raise ValueError(
                    f"embedding 返回数量异常：请求 {len(unique_entities)} 条，实际 {len(response.data)} 条"
                )
            logger.info(
                "embedding 完成：模型=%s，实体数=%d，向量数=%d",
                _EMBEDDING_MODEL_NAME,
                len(unique_entities),
                len(embeddings),
            )
            record_token_usage(response)
            record_request_success()
            return embeddings
        except Exception as e:
            base = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
            jitter = random.uniform(0, 1) if _RETRY_JITTER else 0
            delay = min(base + jitter, _RETRY_MAX_DELAY)
            print(f"\n  [重试 {attempt}/{_MAX_RETRIES}] embedding 调用失败: {e}，{delay:.1f}s 后重试")
            logger.warning("embedding 调用失败 (attempt=%d/%d): %s", attempt, _MAX_RETRIES, e)
            if attempt < _MAX_RETRIES:
                time.sleep(delay)
            else:
                logger.error("embedding 已达最大重试次数 (%d)，放弃本批实体。最后异常: %s", _MAX_RETRIES, e)
                record_request_failure()
                raise


# ── Step 2：相似度计算与分流 ──────────────────────────────────────────────────



# ── Step 3a：高置信直接判 SAME ────────────────────────────────────────────────



# ── Step 3b：LLM 精判 ─────────────────────────────────────────────────────────

PAIRWISE_SYSTEM_PROMPT = """\
You are a terminology judge for scientific knowledge graphs.
Your ONLY job: decide if two terms are SAME or DIFFERENT.

Rules:
- SAME: they refer to exactly the same entity (including abbreviation vs full name, minor spelling variants).
- DIFFERENT: they refer to distinct entities, even if they belong to the same family or are related.

CRITICAL FORMAT RULE:
Your response must contain EXACTLY ONE of these two words on its own line: SAME or DIFFERENT.
Spell DIFFERENT in full — do NOT reply with DIFF or other abbreviations.
Do NOT add any explanation. Do NOT say "Okay" or "Sure". Just the label.\
"""

PAIRWISE_USER_TEMPLATE = "Term A: {term_a}\nTerm B: {term_b}"


def _judge_candidate_pairs_sequential(
    client: OpenAI,
    pairs: list[dict],
) -> list[dict]:
    """对 route="llm" 的候选对调用 LLM 做 SAME/DIFFERENT 精判。

    Args:
        client: OpenAI 客户端。
        pairs:  经 build_similarity_pairs 产出的候选对（只处理 llm 路由）。

    Returns:
        结果记录列表，每条格式：
        {
            "term_a":    str,   # 字典序较小的一端（保证无向）
            "term_b":    str,   # 字典序较大的一端
            "score":     float,
            "label":     "SAME" | "DIFFERENT",
            "via":       "llm",
            "raw_label": str,   # LLM 原始输出片段（调试用）
        }
    """
    _VALID_LABELS = {"SAME", "DIFFERENT"}

    results: list[dict] = []
    skipped = 0
    counts = {"SAME": 0, "DIFFERENT": 0, "fallback": 0}

    for pair in pairs:
        if pair.get("route") != "llm":
            skipped += 1
            continue

        term_a_raw = pair.get("term_a", "")
        term_b_raw = pair.get("term_b", "")
        score = float(pair.get("score", 0.0))

        # 统一顺序（字典序小的为 term_a），保证同一对不论进入顺序结果一致
        term_a, term_b = (
            (term_a_raw, term_b_raw)
            if term_a_raw <= term_b_raw
            else (term_b_raw, term_a_raw)
        )

        user_msg = PAIRWISE_USER_TEMPLATE.format(term_a=term_a, term_b=term_b)

        label: str | None = None
        raw_output = ""

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = client.chat.completions.create(
                    model=_MODEL_NAME,
                    messages=[
                        {"role": "system", "content": PAIRWISE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0,
                    top_p=1,
                    seed=42,
                    extra_body={"top_k": 1},
                    max_tokens=512,
                    timeout=_REQUEST_TIMEOUT,
                )
                record_token_usage(response)
                msg = response.choices[0].message
                raw_output = msg.content or ""
                if not raw_output.strip():
                    for attr in ("reasoning", "reasoning_content", "thinking"):
                        alt = getattr(msg, attr, None)
                        if isinstance(alt, str) and alt.strip():
                            raw_output = alt
                            break

                cleaned = clean_reasoning_output(raw_output)

                # ── 多策略解析标签 ──
                # 策略 1: 严格大写匹配（优先），避免推理文本中小写的 same/different 干扰
                strict_labels = re.findall(r'\b(SAME|DIFFERENT)\b', cleaned)
                if strict_labels:
                    label = strict_labels[-1]
                    break

                # 策略 2: 模式匹配（"answer is X", "Answer: X", "→ X", "**X**"）
                answer_match = re.search(
                    r'(?:answer\s*(?:is|:)\s*|→\s*|\*\*)(SAME|DIFFERENT|DIFF)\b',
                    cleaned,
                    re.IGNORECASE,
                )
                if answer_match:
                    w = answer_match.group(1).upper()
                    label = "DIFFERENT" if w == "DIFF" else w
                    break

                # 策略 2b: 部分模型只输出缩写 DIFF（与 DIFFERENT 词边界不重叠）
                if re.search(r'\bDIFF\b', cleaned, re.IGNORECASE):
                    label = "DIFFERENT"
                    break

                # 策略 3: 最后一行独立词匹配
                last_lines = [l.strip() for l in cleaned.strip().splitlines() if l.strip()]
                if last_lines:
                    last_word = re.sub(r'[^a-zA-Z]', '', last_lines[-1]).upper()
                    if last_word in _VALID_LABELS:
                        label = last_word
                        break
                    if last_word == "DIFF":
                        label = "DIFFERENT"
                        break

                logger.warning(
                    "LLM 输出无合法标签 (attempt=%d/%d): %r，pair=(%r, %r)",
                    attempt, _MAX_RETRIES, cleaned.strip()[:120], term_a, term_b,
                )

            except Exception as e:
                logger.warning(
                    "LLM pairwise 调用异常 (attempt=%d/%d): %s，pair=(%r, %r)",
                    attempt, _MAX_RETRIES, e, term_a, term_b,
                )

            if attempt < _MAX_RETRIES:
                base = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
                jitter = random.uniform(0, 1) if _RETRY_JITTER else 0
                time.sleep(min(base + jitter, _RETRY_MAX_DELAY))

        # 重试耗尽仍无有效标签 → 保守兜底 DIFFERENT
        if label is None:
            label = "DIFFERENT"
            counts["fallback"] += 1
            logger.warning(
                "pair (%r, %r) 判别失败，兜底为 DIFFERENT，raw_output=%r",
                term_a, term_b, raw_output[:200],
            )
        else:
            counts[label] += 1

        results.append(
            {
                "term_a": term_a,
                "term_b": term_b,
                "score": score,
                "label": label,
                "via": "llm",
                "raw_label": raw_output[:200],
            }
        )

    logger.info(
        "LLM 精判完成：输入=%d，输出=%d，SAME=%d，DIFFERENT=%d，fallback=%d，跳过(非llm)=%d",
        len(pairs), len(results),
        counts["SAME"], counts["DIFFERENT"], counts["fallback"], skipped,
    )
    return results


def _parse_pair_label(raw_output: str) -> str | None:
    cleaned = clean_reasoning_output(raw_output)
    strict_labels = re.findall(r"\b(SAME|DIFFERENT)\b", cleaned)
    if strict_labels:
        return strict_labels[-1]
    answer_match = re.search(
        r"(?:answer\s*(?:is|:)\s*|→\s*|\*\*)(SAME|DIFFERENT|DIFF)\b",
        cleaned,
        re.IGNORECASE,
    )
    if answer_match:
        value = answer_match.group(1).upper()
        return "DIFFERENT" if value == "DIFF" else value
    if re.search(r"\bDIFF\b", cleaned, re.IGNORECASE):
        return "DIFFERENT"
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if lines:
        value = re.sub(r"[^a-zA-Z]", "", lines[-1]).upper()
        if value in {"SAME", "DIFFERENT"}:
            return value
        if value == "DIFF":
            return "DIFFERENT"
    return None


def _retry_after_seconds(exc: Exception) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return 0.0
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
        return max(0.0, min(float(value), 300.0))
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _judge_one_pair(client: OpenAI, item: dict) -> dict:
    worker_client = _thread_client(client)
    user_msg = PAIRWISE_USER_TEMPLATE.format(term_a=item["term_a"], term_b=item["term_b"])
    raw_output = ""
    transient_error = False
    global_cooldown = 0.0
    record_logical_request()
    for attempt in range(1, _MAX_RETRIES + 1):
        retry_after_delay = 0.0
        try:
            record_http_attempt(retry=attempt > 1)
            response = worker_client.chat.completions.create(
                model=_MODEL_NAME,
                messages=[
                    {"role": "system", "content": PAIRWISE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0,
                top_p=1,
                seed=42,
                extra_body={"top_k": 1},
                max_tokens=512,
                timeout=_REQUEST_TIMEOUT,
            )
            record_token_usage(response)
            message = response.choices[0].message
            raw_output = message.content or ""
            if not raw_output.strip():
                for attr in ("reasoning", "reasoning_content", "thinking"):
                    alternate = getattr(message, attr, None)
                    if isinstance(alternate, str) and alternate.strip():
                        raw_output = alternate
                        break
            label = _parse_pair_label(raw_output)
            if label is not None:
                record_request_success()
                return {
                    **item,
                    "label": label,
                    "raw_label": raw_output[:200],
                    "fallback": False,
                    "transient_error": transient_error,
                    "global_cooldown": global_cooldown,
                }
            logger.warning(
                "LLM 输出无合法标签 (attempt=%d/%d): %r，pair=(%r, %r)",
                attempt,
                _MAX_RETRIES,
                clean_reasoning_output(raw_output)[:120],
                item["term_a"],
                item["term_b"],
            )
        except Exception as exc:
            retry_after_delay = _retry_after_seconds(exc)
            global_cooldown = max(global_cooldown, retry_after_delay)
            error_text = str(exc).lower()
            transient_error = transient_error or any(
                token in error_text
                for token in ("429", "timeout", "timed out", "500", "502", "503", "504")
            )
            logger.warning(
                "LLM pairwise 调用异常 (attempt=%d/%d): %s，pair=(%r, %r)",
                attempt,
                _MAX_RETRIES,
                exc,
                item["term_a"],
                item["term_b"],
            )
        if attempt < _MAX_RETRIES:
            base = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
            jitter = random.uniform(0, 1) if _RETRY_JITTER else 0
            backoff = min(base + jitter, _RETRY_MAX_DELAY)
            time.sleep(max(backoff, retry_after_delay))
    record_request_failure()
    return {
        **item,
        "label": "DIFFERENT",
        "raw_label": raw_output[:200],
        "fallback": True,
        "transient_error": transient_error,
        "global_cooldown": global_cooldown,
    }


def judge_candidate_pairs_with_llm(
    client: OpenAI,
    pairs: list[dict],
    entity_type: str = "",
) -> list[dict]:
    """缓存优先、输出顺序稳定的自适应并发实体对精判。"""
    valid_pairs = [pair for pair in pairs if pair.get("route") == "llm"]
    skipped = len(pairs) - len(valid_pairs)
    if not valid_pairs:
        return []

    prompt_hash = hashlib.sha256(
        (PAIRWISE_SYSTEM_PROMPT + "\0" + PAIRWISE_USER_TEMPLATE).encode("utf-8")
    ).hexdigest()
    rules_hash = hashlib.sha256(_RULES_FILE.read_bytes()).hexdigest()
    prepared: list[dict] = []
    for index, pair in enumerate(valid_pairs):
        cache_key, term_a, term_b = decision_key(
            model=_MODEL_NAME,
            entity_type=entity_type,
            term_a=str(pair.get("term_a") or ""),
            term_b=str(pair.get("term_b") or ""),
            prompt_hash=prompt_hash,
            rules_hash=rules_hash,
        )
        prepared.append(
            {
                "index": index,
                "cache_key": cache_key,
                "term_a": term_a,
                "term_b": term_b,
                "score": float(pair.get("score", 0.0)),
            }
        )

    persistent = (
        _DECISION_CACHE.get_many(item["cache_key"] for item in prepared)
        if _DECISION_CACHE is not None
        else {}
    )
    results_by_index: dict[int, dict] = {}
    missing_by_key: dict[str, dict] = {}
    duplicate_indices: dict[str, list[int]] = {}
    completed_pairs = 0

    def mark_completed(count: int = 1) -> None:
        nonlocal completed_pairs
        previous = completed_pairs
        completed_pairs += count
        if _PROGRESS_CALLBACK and completed_pairs // 25 > previous // 25:
            _PROGRESS_CALLBACK(metrics_snapshot())

    for item in prepared:
        key = item["cache_key"]
        cached = _RUN_DECISIONS.get(key)
        label = str((cached or {}).get("label") or persistent.get(key) or "")
        if label in {"SAME", "DIFFERENT"}:
            record_cache_hits()
            result = {
                "term_a": item["term_a"],
                "term_b": item["term_b"],
                "score": item["score"],
                "label": label,
                "via": "cache",
                "raw_label": "",
                "fallback": False,
            }
            results_by_index[item["index"]] = result
            _RUN_DECISIONS[key] = result
            mark_completed()
        elif key in missing_by_key:
            duplicate_indices.setdefault(key, []).append(item["index"])
        else:
            missing_by_key[key] = item

    missing = list(missing_by_key.values())
    current_limit = min(_PAIR_CONCURRENCY_MIN, _PAIR_CONCURRENCY_MAX)
    success_streak = 0
    if missing:
        with ThreadPoolExecutor(
            max_workers=_PAIR_CONCURRENCY_MAX,
            thread_name_prefix="synonym-pair",
        ) as executor:
            source = iter(missing)
            active: dict = {}
            exhausted = False
            while active or not exhausted:
                while not exhausted and len(active) < current_limit:
                    try:
                        item = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                    active[executor.submit(_judge_one_pair, client, item)] = item
                if not active:
                    continue
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    item = active.pop(future)
                    judged = future.result()
                    result = {
                        "term_a": judged["term_a"],
                        "term_b": judged["term_b"],
                        "score": judged["score"],
                        "label": judged["label"],
                        "via": "llm",
                        "raw_label": judged["raw_label"],
                        "fallback": judged["fallback"],
                    }
                    results_by_index[item["index"]] = result
                    _RUN_DECISIONS[item["cache_key"]] = result
                    for duplicate_index in duplicate_indices.get(item["cache_key"], []):
                        duplicate_item = prepared[duplicate_index]
                        results_by_index[duplicate_index] = {
                            **result,
                            "score": duplicate_item["score"],
                            "via": "cache",
                        }
                        record_cache_hits()
                    mark_completed(1 + len(duplicate_indices.get(item["cache_key"], [])))
                    if not judged["fallback"] and _DECISION_CACHE is not None:
                        _DECISION_CACHE.put(
                            cache_key=item["cache_key"],
                            model=_MODEL_NAME,
                            entity_type=entity_type,
                            term_a=item["term_a"],
                            term_b=item["term_b"],
                            prompt_hash=prompt_hash,
                            rules_hash=rules_hash,
                            label=judged["label"],
                        )
                    if judged["transient_error"]:
                        current_limit = max(_PAIR_CONCURRENCY_MIN, current_limit - 1)
                        success_streak = 0
                        cooldown = max(
                            min(_RETRY_BASE_DELAY, 2.0),
                            float(judged.get("global_cooldown") or 0),
                        )
                        time.sleep(cooldown)
                    else:
                        success_streak += 1
                        if success_streak >= 32 and current_limit < _PAIR_CONCURRENCY_MAX:
                            current_limit += 1
                            success_streak = 0

    results = [results_by_index[index] for index in range(len(prepared))]
    same_count = sum(1 for item in results if item["label"] == "SAME")
    different_count = len(results) - same_count
    fallback_count = sum(1 for item in results if item.get("fallback"))
    cache_count = sum(1 for item in results if item["via"] == "cache")
    logger.info(
        "LLM 精判完成：输入=%d，输出=%d，SAME=%d，DIFFERENT=%d，fallback=%d，cache=%d，跳过(非llm)=%d，并发=%d-%d",
        len(valid_pairs),
        len(results),
        same_count,
        different_count,
        fallback_count,
        cache_count,
        skipped,
        _PAIR_CONCURRENCY_MIN,
        _PAIR_CONCURRENCY_MAX,
    )
    return results


# ── Step 4：动作执行 ───────────────────────────────────────────────────────────

def apply_decision_rules(results: list[dict]) -> dict:
    """根据规则表，把 SAME/DIFFERENT 的结果转为结构化输出。

    规则从 synonym_decision_rules.yaml 中读取：
        SAME      -> merge_nodes + store_aliases
        DIFFERENT -> ignore

    Args:
        results: build_auto_same_results 和 judge_candidate_pairs_with_llm 的合并输出。

    Returns:
        {
            "same_groups":  list[list[str]],  # 每组为一个同义词连通簇
            "pair_results": list[dict],       # 原始判别记录（含 score/label/via）
        }
    """
    rules = _load_rules()
    actions = rules.get("actions", {})

    # ── 并查集 ──
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for rec in results:
        label = rec.get("label", "DIFFERENT")
        term_a = rec["term_a"]
        term_b = rec["term_b"]
        action = actions.get(label, {})

        if action.get("merge_nodes"):
            parent.setdefault(term_a, term_a)
            parent.setdefault(term_b, term_b)
            union(term_a, term_b)

    # ── 收集连通簇 ──
    groups_map: dict[str, list[str]] = {}
    for node in parent:
        root = find(node)
        groups_map.setdefault(root, []).append(node)

    same_groups = [sorted(g) for g in groups_map.values() if len(g) > 1]

    logger.info(
        "规则执行完成：same_groups=%d（含 %d 个实体），输入记录=%d",
        len(same_groups),
        sum(len(g) for g in same_groups),
        len(results),
    )

    return {
        "same_groups": same_groups,
        "pair_results": results,
    }


# ── Step 4 辅助：canonical 选择 ───────────────────────────────────────────────





# ── Step 5：合并簇 → synonym_map ──────────────────────────────────────────────



# ── 对外接口 ───────────────────────────────────────────────────────────────────

def detect_synonyms(
    client: OpenAI,
    entities: list[str],
    batch_no: int = 1,
    total: int = 1,
    embedding_client: OpenAI | None = None,
    entity_type: str = "",
    query_entities: set[str] | None = None,
) -> dict[str, str]:
    """对一批实体名执行同义词判断的全部操作。

    Args:
        client:    OpenAI 客户端。
        entities:  已由调用方选好的实体名列表（不含分批/轮次逻辑）。
        batch_no:  当前批次编号（仅用于日志）。
        total:     总批次数（仅用于日志）。

    Returns:
        synonym_map: {变体: 规范名} 字典。
    """
    rules = _load_rules()
    thresholds = rules["thresholds"]

    # Step 1: 生成 embedding
    embeddings = get_entity_embeddings(embedding_client or client, entities)

    # Step 2: 计算两两相似度，按阈值分流
    pairs = build_similarity_pairs(
        embeddings,
        auto_same_threshold=thresholds["auto_same"],
        llm_threshold=thresholds["llm_review"],
        query_terms=query_entities,
    )

    auto_pairs = [p for p in pairs if p["route"] == "auto_same"]
    llm_pairs  = [p for p in pairs if p["route"] == "llm"]

    logger.info(
        "第 %d/%d 批：共 %d 对候选；auto_same=%d，llm=%d，drop=%d",
        batch_no, total,
        len([p for p in pairs if p["route"] != "drop"]),
        len(auto_pairs), len(llm_pairs),
        len([p for p in pairs if p["route"] == "drop"]),
    )

    # Step 3: 判别
    auto_results = build_auto_same_results(auto_pairs)
    llm_results  = judge_candidate_pairs_with_llm(client, llm_pairs, entity_type=entity_type)
    all_results  = auto_results + llm_results

    # Step 4: 执行规则动作
    decision = apply_decision_rules(all_results)

    # Step 5: 合并簇 → synonym_map
    return build_synonym_map_from_groups(decision["same_groups"])
