
import json
import logging
import os
import random
import shutil
import re
import sys
import time
import urllib.request
from pathlib import Path
from types import ModuleType

from ..resources import resource_path
from ..shared.resource_loader import load_single_extraction_prompt
from ..shared.request_metrics import (
    clean_reasoning_output,
    format_token_usage,
    record_http_attempt,
    record_logical_request,
    record_request_failure,
    record_request_success,
    record_token_usage,
)
from ..shared.timing import KVCacheTiming


from . import config as _config_module
from . import normalization as _normalization_module
from . import orphan_repair as _orphan_repair_module
from . import output_store as _output_store_module
from . import paper_parser as _paper_parser_module
from . import resources as _resources_module
from . import response_parser as _response_parser_module


LEGACY_MODULE_DIR = Path(__file__).resolve().parents[1]

from .normalization import (
    _canonical_relation_key,
    _collapse_repeated_phrases,
    _entity_type_lookup,
    _ontology_strip_keys_like_keywords,
    _paper_id_for_relationship,
    _parse_relationship_endpoints,
    _parse_relationship_triplet,
    _reject_relationship_reason,
    _relation_surface_key_pairs,
    _relation_surfaces,
    _relationship_statement,
    _replace_standalone_abbreviation,
    _strip_trailing_paren_label,
    _structured_lookup,
    _validate_extraction,
    _validate_relationship_endpoints,
    finalize_structured_relationships,
    normalize_entity_name,
)
from .config import DEFAULTS


_KV_CACHE_TIMING = KVCacheTiming()

from .orphan_repair import _parse_entity_type_choice, _parse_orphan_diagnose_response
from .output_store import (
    RunOutputPaths,
    allocate_next_run_dir,
    load_progress as load_progress_file,
    replace_file_handler,
    save_progress as save_progress_file,
)
from .paper_parser import (
    _completed_tokens,
    _keywords_raw_header_line,
    parse_papers,
    progress_slot_key,
)
from .resources import (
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


OLLAMA_BASE_URL = DEFAULTS.base_url
OLLAMA_API_KEY = DEFAULTS.api_key
MODEL_NAME = DEFAULTS.model_name

PAPERS_FILE = DEFAULTS.papers_file
MAX_PAPERS = DEFAULTS.max_papers
OUTPUT_ROOT = DEFAULTS.output_root
KEYWORDS_OUT = "keywords.txt"
KEYWORDS_RAW_OUT = "keywords_raw.txt"
RELATIONS_OUT = "relationships.txt"
STRUCTURED_RELATIONS_OUT = "relationships_structured.json"
PROGRESS_FILE = "progress.json"
MAX_RETRIES = DEFAULTS.max_retries
RETRY_BASE_DELAY = DEFAULTS.retry_base_delay
RETRY_MAX_DELAY = DEFAULTS.retry_max_delay
RETRY_JITTER = DEFAULTS.retry_jitter
REQUEST_TIMEOUT = DEFAULTS.request_timeout
LOG_FILE = "extract_errors.log"
# Ollama 默认 num_ctx 仅 4096，长 abstract 会把输出挤掉（典型表现：###ONTOLOGY### 段被截断）。
# Long abstracts need a large context window; reduce this if the backend cannot support it.
LLM_NUM_CTX = DEFAULTS.llm_num_ctx
LLM_MAX_TOKENS_EXTRACT = DEFAULTS.extraction_max_tokens  # 主抽取输出上限
LLM_MAX_TOKENS_ORPHAN = DEFAULTS.orphan_max_tokens        # 孤儿修复输出上限
# 与关键词列表「去行末括号」规则一致，用于对齐 ontology 键，避免 Step 2 按 keywords 查 ontology 失败
_TRAILING_PAREN_IN_LABEL = re.compile(r"\s*\([^)]+\)$")






# ──────────────────────────────────────────────

try:
    from openai import OpenAI
except ImportError:  # Offline analysis and tests must remain importable.
    OpenAI = None  # type: ignore[assignment,misc]

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("提示：安装 tqdm 可显示进度条（pip install tqdm）")

logger = logging.getLogger("extract")
logger.setLevel(logging.DEBUG)
_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
if not logger.handlers:
    _fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    _fh.setLevel(logging.WARNING)
    _fh.setFormatter(_fmt)
    logger.addHandler(_fh)
    _ch = logging.StreamHandler()
    _ch.setLevel(logging.INFO)
    _ch.setFormatter(_fmt)
    logger.addHandler(_ch)


def allocate_next_run_output_dir(base_dir: Path) -> Path:
    """在 base_dir/OUTPUT_ROOT 下创建递增数字子目录（1, 2, 3…）。"""
    return allocate_next_run_dir(base_dir, OUTPUT_ROOT)


LLM_RAW_OUT = "llm_raw_response.txt"
PARSE_DIAG_OUT = "parse_diagnostics.txt"


def configure_run_outputs(run_dir: Path) -> None:
    global KEYWORDS_OUT, KEYWORDS_RAW_OUT, RELATIONS_OUT, STRUCTURED_RELATIONS_OUT, PROGRESS_FILE, LOG_FILE
    global LLM_RAW_OUT, PARSE_DIAG_OUT
    paths = RunOutputPaths.from_run_dir(run_dir)
    KEYWORDS_OUT = str(paths.keywords)
    KEYWORDS_RAW_OUT = str(paths.keywords_raw)
    RELATIONS_OUT = str(paths.relationships)
    STRUCTURED_RELATIONS_OUT = str(paths.structured_relationships)
    PROGRESS_FILE = str(paths.progress)
    LOG_FILE = str(paths.log)
    LLM_RAW_OUT = str(paths.llm_raw)
    PARSE_DIAG_OUT = str(paths.parse_diagnostics)
    replace_file_handler(logger, _fmt, paths.log)


ONTOLOGY_FILE = "ontology_entities.yaml"
RELATION_ONTOLOGY_FILE = "ontology_relations.yaml"
ORPHAN_PROMPTS_FILE = "orphan_diagnosis_prompts.yaml"

_ONTOLOGY_ENTITIES_DOC: dict | None = None














EXTRACTION_SYSTEM_PROMPT = _resources_module._load_extraction_prompt()
CANONICAL_PROMPT_TEMPLATE = load_single_extraction_prompt()


_ORPHAN_PROMPTS_CACHE: dict | None = None












def _extract_message_text(message) -> str:
    """从 LLM 回复中提取正文。

    Ollama 上 deepseek-r1 / Qwen3 等 thinking 模型可能把输出放在
    reasoning / reasoning_content / thinking 字段，content 为空。
    此函数依次检查各字段，并剥离 <think> 标签。
    """
    c = message.content or ""
    if c.strip():
        text = c
    else:
        text = ""
        for attr in ("reasoning", "reasoning_content", "thinking"):
            alt = getattr(message, attr, None)
            if isinstance(alt, str) and alt.strip():
                text = alt
                break
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text


def call_llm(client: OpenAI, system_prompt: str, user_message: str) -> str:
    """调用 LLM，支持重试"""
    record_logical_request()
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            record_http_attempt(retry=attempt > 1)
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=0,
                top_p=1,
                seed=42,
                extra_body={"top_k": 1, "num_ctx": LLM_NUM_CTX},
                max_tokens=LLM_MAX_TOKENS_EXTRACT,
                timeout=REQUEST_TIMEOUT,
            )
            record_token_usage(response)
            record_request_success()
            choice = response.choices[0]
            finish = getattr(choice, "finish_reason", None)
            if finish == "length":
                logger.warning(
                    "LLM 输出疑似被 max_tokens=%d 截断（finish_reason=length），"
                    "请考虑提升 LLM_MAX_TOKENS_EXTRACT 或缩短输入",
                    LLM_MAX_TOKENS_EXTRACT,
                )
            return _extract_message_text(choice.message)
        except Exception as e:
            base = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            jitter = random.uniform(0, 1) if RETRY_JITTER else 0
            delay = min(base + jitter, RETRY_MAX_DELAY)
            print(f"\n  [重试 {attempt}/{MAX_RETRIES}] 调用失败: {e}，{delay:.1f}s 后重试")
            logger.warning("LLM 调用失败 (attempt=%d/%d): %s", attempt, MAX_RETRIES, e)
            if attempt < MAX_RETRIES:
                time.sleep(delay)
            else:
                print(f"  [跳过] 已达最大重试次数，返回空结果")
                logger.error("已达最大重试次数 (%d)，放弃本次请求。最后异常: %s", MAX_RETRIES, e)
                record_request_failure()
                return ""








def _dump_llm_raw_response(response: str, paper: dict) -> None:
    """把单篇 LLM 原始回复追加写入 ``LLM_RAW_OUT``，前后带分隔与论文标识。"""
    try:
        slot = progress_slot_key(paper)
    except Exception:
        slot = paper.get("index")
    header = (
        "=" * 80 + "\n"
        f"slot={slot} source_paper_index={paper.get('index')} "
        f"title={paper.get('title', '')[:120]}\n"
        + "=" * 80 + "\n"
    )
    with open(LLM_RAW_OUT, "a", encoding="utf-8") as f:
        f.write(header)
        f.write(response if isinstance(response, str) else str(response))
        if not (isinstance(response, str) and response.endswith("\n")):
            f.write("\n")
        f.write("\n")


def _dump_parse_diagnostics(
    diag: dict,
    keywords: list[str],
    ontology_map: dict[str, str],
    paper: dict,
) -> None:
    """汇总每篇的解析诊断：被吞掉的 ONTOLOGY 行、KEYWORDS 与 ontology_map 的对齐情况。"""
    try:
        slot = progress_slot_key(paper)
    except Exception:
        slot = paper.get("index")
    orphans = [kw for kw in keywords if kw not in ontology_map]
    extras = [k for k in ontology_map if k not in set(keywords)]
    discarded = diag.get("discarded_onto_lines") or []

    lines: list[str] = []
    lines.append("=" * 80)
    lines.append(
        f"slot={slot} source_paper_index={paper.get('index')} "
        f"title={paper.get('title', '')[:120]}"
    )
    lines.append(
        "sections: "
        f"KEYWORDS={diag.get('kw_section_found')} "
        f"ONTOLOGY={diag.get('onto_section_found')} "
        f"RELATIONSHIPS={diag.get('rel_section_found')} "
        f"SYNONYMS={diag.get('syn_section_found')}"
    )
    lines.append(
        f"counts: keywords={len(keywords)} ontology_rows={len(ontology_map)} "
        f"orphan_keywords={len(orphans)} ontology_keys_not_in_keywords={len(extras)} "
        f"discarded_onto_lines={len(discarded)}"
    )

    if orphans:
        lines.append("orphan keywords (in ###KEYWORDS### but no entry in ontology_map):")
        for kw in orphans:
            lines.append(f"  - {kw!r}")

    if extras:
        lines.append("ontology keys not present in ###KEYWORDS### (likely surface-form mismatch):")
        for k in extras:
            lines.append(f"  - {k!r} -> {ontology_map[k]}")

    if discarded:
        lines.append("discarded ONTOLOGY lines (raw text + reason):")
        for raw, reason in discarded:
            lines.append(f"  - {reason}: {raw!r}")

    lines.append("")
    with open(PARSE_DIAG_OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def reset_kv_cache_timing_stats() -> None:
    _KV_CACHE_TIMING.reset()


def get_kv_cache_timing_stats() -> dict:
    return _KV_CACHE_TIMING.snapshot()


def clear_model_cache():
    started = time.perf_counter()
    success = False
    try:
        payload = json.dumps({"model": MODEL_NAME, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30):
            pass
        success = True
        print(f"已清除模型 KV 缓存（已卸载显存模型）：{MODEL_NAME}")
    except Exception as e:
        print(f"警告：清除 KV 缓存失败（{e}）。将继续运行，但可能复用旧缓存。")
    finally:
        elapsed = time.perf_counter() - started
        _KV_CACHE_TIMING.record(elapsed, success=success)
        print(
            f"[TIMER DETAIL] 清空 KV Cache [single_extraction]: "
            f"{elapsed:.2f} 秒 | success={success}",
            flush=True,
        )


def load_progress() -> dict:
    return load_progress_file(PROGRESS_FILE)


def save_progress(progress: dict):
    save_progress_file(PROGRESS_FILE, progress)




_RELATION_SURFACES_CACHE: tuple[str, ...] | None = None
_RELATION_SURFACE_KEY_CACHE: tuple[tuple[str, str], ...] | None = None

GENERIC_ENTITY_NAMES = {
    "accuracy",
    "adaptability",
    "bias",
    "efficiency",
    "effectiveness",
    "generalization",
    "performance",
    "robustness",
    "scalability",
    "safety",
    "quality",
    "result",
    "results",
    "score",
    "scores",
}


































def _classify_orphan_entity_with_llm(
    client: OpenAI,
    entity: str,
    paper_title: str,
    paper_abstract: str,
) -> str | None:
    """LLM 强制从合法实体类型中为单个 keyword 选一个类型。

    LLM 多次重试仍无法解析时返回 ``None``，由调用方决定丢弃。
    """
    prompts = _load_orphan_prompts().get("keyword_orphan_classify") or {}
    sys_prompt = (prompts.get("system") or "").replace(
        "{{ONTOLOGY}}", _render_ontology_block()
    )
    user_tmpl = prompts.get("user_template") or ""

    candidates = sorted(get_valid_entity_types())
    cand_lines = "\n".join(f"  - {c}" for c in candidates)
    user_msg = user_tmpl.format(
        title=paper_title,
        abstract=paper_abstract,
        entity=entity,
        candidate_lines=cand_lines,
    )

    record_logical_request()
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            record_http_attempt(retry=attempt > 1)
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0,
                top_p=1,
                seed=42,
                extra_body={"top_k": 1, "num_ctx": LLM_NUM_CTX},
                max_tokens=LLM_MAX_TOKENS_ORPHAN,
                timeout=REQUEST_TIMEOUT,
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
            picked = _parse_entity_type_choice(raw_output, candidates)
            if picked is not None:
                record_request_success()
                logger.info(
                    "孤儿实体已由 LLM 分类：%r → %r (论文: %s)",
                    entity, picked, paper_title[:60],
                )
                return picked
            logger.warning(
                "孤儿实体分类 LLM 输出无法解析 (attempt %d/%d)：entity=%r raw=%r",
                attempt, MAX_RETRIES, entity, raw_output[:300],
            )
        except Exception as e:
            logger.warning(
                "孤儿实体分类 LLM 调用异常 (attempt %d/%d)：entity=%r err=%s",
                attempt, MAX_RETRIES, entity, e,
            )
        if attempt < MAX_RETRIES:
            base = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            jitter = random.uniform(0, 1) if RETRY_JITTER else 0
            time.sleep(min(base + jitter, RETRY_MAX_DELAY))

    logger.error(
        "孤儿实体分类 LLM 多次失败，将丢弃该实体: entity=%r (论文: %s)",
        entity, paper_title[:60],
    )
    record_request_failure()
    return None




def _diagnose_orphan_relationship_endpoint(
    client: OpenAI,
    orphan: str,
    paper_title: str,
    paper_abstract: str,
    keywords: list[str],
    ontology_map: dict[str, str],
) -> tuple[str, str | None]:
    """对单个孤儿端点调 LLM 做 A/B/C 三选一决策。

    返回 ``("ALIAS", canonical)`` / ``("ADD", type)`` / ``("DROP", None)``。
    LLM 多次失败时按 ``DROP`` 处理（保守删除疑似坏关系句，避免引入未经核实的边）。
    """
    prompts = _load_orphan_prompts().get("relationship_orphan_diagnose") or {}
    sys_prompt = (prompts.get("system") or "").replace(
        "{{ONTOLOGY}}", _render_ontology_block()
    )
    user_tmpl = prompts.get("user_template") or ""

    valid_types = sorted(get_valid_entity_types())
    kw_list = "\n".join(
        f"  - {kw} [{ontology_map.get(kw, '?')}]" for kw in keywords
    ) or "  (none)"
    user_msg = user_tmpl.format(
        title=paper_title,
        abstract=paper_abstract,
        orphan=orphan,
        keyword_list=kw_list,
        valid_types=", ".join(valid_types),
    )

    record_logical_request()
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            record_http_attempt(retry=attempt > 1)
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0,
                top_p=1,
                seed=42,
                extra_body={"top_k": 1, "num_ctx": LLM_NUM_CTX},
                max_tokens=LLM_MAX_TOKENS_ORPHAN,
                timeout=REQUEST_TIMEOUT,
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
            parsed = _parse_orphan_diagnose_response(
                raw_output, keywords, valid_types,
            )
            if parsed is not None:
                record_request_success()
                action, payload = parsed
                logger.info(
                    "孤儿端点诊断：orphan=%r → %s%s (论文: %s)",
                    orphan,
                    action,
                    f" {payload!r}" if payload else "",
                    paper_title[:60],
                )
                return parsed
            logger.warning(
                "孤儿端点诊断输出无法解析 (attempt %d/%d)：orphan=%r raw=%r",
                attempt, MAX_RETRIES, orphan, raw_output[:300],
            )
        except Exception as e:
            logger.warning(
                "孤儿端点诊断 LLM 调用异常 (attempt %d/%d)：orphan=%r err=%s",
                attempt, MAX_RETRIES, orphan, e,
            )
        if attempt < MAX_RETRIES:
            base = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            jitter = random.uniform(0, 1) if RETRY_JITTER else 0
            time.sleep(min(base + jitter, RETRY_MAX_DELAY))

    logger.error(
        "孤儿端点诊断多次失败，按 DROP 处理: orphan=%r (论文: %s)",
        orphan, paper_title[:60],
    )
    record_request_failure()
    return ("DROP", None)


def _rewrite_endpoint_in_relationship(
    rel: str, orphan: str, canonical: str,
) -> str:
    """把关系句中作为独立词出现的 ``orphan`` 替换为 ``canonical``（仅替换首次匹配）。"""
    if not orphan or orphan == canonical:
        return rel
    pattern = re.compile(
        r"(?<![A-Za-z0-9_-])" + re.escape(orphan) + r"(?![A-Za-z0-9_-])"
    )
    return pattern.sub(canonical, rel, count=1)


def _repair_orphan_relationship_endpoints(
    client: OpenAI,
    keywords: list[str],
    relationships: list[str],
    ontology_map: dict[str, str],
    paper: dict,
) -> tuple[list[str], list[str], dict[str, str]]:
    """检测并修复关系句中的「端点孤儿」。

    流程：
    1. 解析每条关系句的 subject/object，找出未出现在 ``keywords`` 中的端点；
    2. 对每个孤儿端点调 LLM 做 A/B/C 三选一：
       - ALIAS：改写关系句，把 orphan 替换为 canonical 名；
       - ADD：补进 keywords / ontology_map；
       - DROP：删除涉及该 orphan 的关系句。
    3. 同一 orphan 在同一篇论文里只问一次，所有命中处统一处理。
    """
    known_lower = {kw.strip().lower() for kw in keywords if kw.strip()}

    orphans_in_order: list[str] = []
    seen: set[str] = set()
    for rel in relationships:
        ep = _parse_relationship_endpoints(rel)
        if ep is None:
            continue
        for e in ep:
            es = e.strip()
            if not es:
                continue
            if es.lower() in known_lower:
                continue
            if es in seen:
                continue
            seen.add(es)
            orphans_in_order.append(es)

    if not orphans_in_order:
        return keywords, relationships, ontology_map

    logger.warning(
        "发现 %d 个关系端点未在关键词中，逐个调 LLM 诊断 A/B/C：%s (论文: %s)",
        len(orphans_in_order),
        orphans_in_order[:5],
        paper["title"][:60],
    )

    alias_map: dict[str, str] = {}
    add_map: dict[str, str] = {}
    drop_set: set[str] = set()

    for orph in orphans_in_order:
        action, payload = _diagnose_orphan_relationship_endpoint(
            client,
            orph,
            paper["title"],
            paper["abstract"],
            keywords,
            ontology_map,
        )
        if action == "ALIAS" and payload:
            alias_map[orph.lower()] = payload
        elif action == "ADD" and payload:
            add_map[orph] = payload
        else:
            drop_set.add(orph.lower())

    new_keywords = list(keywords)
    new_ontology = dict(ontology_map)
    for ent, et in add_map.items():
        if ent not in new_keywords:
            new_keywords.append(ent)
        new_ontology[ent] = et

    new_relationships: list[str] = []
    for rel in relationships:
        ep = _parse_relationship_endpoints(rel)
        if ep is None:
            new_relationships.append(rel)
            continue
        s, o = ep
        if s.lower() in drop_set or o.lower() in drop_set:
            logger.warning(
                "孤儿端点诊断 DROP：移除关系句 %r (论文: %s)",
                rel[:140], paper["title"][:60],
            )
            continue
        new_rel = rel
        if s.lower() in alias_map:
            new_rel = _rewrite_endpoint_in_relationship(
                new_rel, s, alias_map[s.lower()],
            )
        if o.lower() in alias_map and o.lower() != s.lower():
            new_rel = _rewrite_endpoint_in_relationship(
                new_rel, o, alias_map[o.lower()],
            )
        new_relationships.append(new_rel)

    return new_keywords, new_relationships, new_ontology


def _drop_entities_and_relations(
    keywords: list[str],
    relationships: list[str],
    ontology_map: dict[str, str],
    dropped: set[str],
    paper_title: str,
) -> tuple[list[str], list[str], dict[str, str]]:
    """从抽取结果中移除指定实体及其关联关系句（端点引用了被丢弃实体）。"""
    if not dropped:
        return keywords, relationships, ontology_map

    dropped_lower = {d.lower() for d in dropped}
    new_keywords = [kw for kw in keywords if kw not in dropped]
    new_ontology = {k: v for k, v in ontology_map.items() if k not in dropped}

    new_relationships: list[str] = []
    for rel in relationships:
        endpoints = _parse_relationship_endpoints(rel)
        if endpoints is None:
            new_relationships.append(rel)
            continue
        if endpoints[0].lower() in dropped_lower or endpoints[1].lower() in dropped_lower:
            logger.warning(
                "关系句因端点引用已丢弃实体被移除: %r (论文: %s)",
                rel[:140], paper_title[:60],
            )
            continue
        new_relationships.append(rel)
    return new_keywords, new_relationships, new_ontology


def extract_one_paper(
    client: OpenAI,
    paper: dict,
) -> tuple[list[str], list[str], list[str], list[dict], list[dict], dict[str, str]]:
    """对单篇论文：LLM 抽取 → 解析 → 去行末括号 → 篇内同义词替换 → 强制补全孤儿类型。

    返回 (keywords_raw, keywords_final, relationships_final, structured_relationships, rejected_relationships, ontology_map)。
    keywords_raw 与解析后写入 keywords_raw.txt 的行一致（未去括号、未篇内替换）。
    ontology_map: {实体名: 类型}，篇内同义词替换 + 孤儿补类型 后的实体名。
    保证 set(keywords_final) ⊆ ontology_map.keys()；LLM 始终无法分类的实体会被丢弃。
    """
    user_msg = f"Title: {paper['title']}\n\nAbstract: {paper['abstract']}"
    response = call_llm(client, EXTRACTION_SYSTEM_PROMPT, user_msg)
    _dump_llm_raw_response(response, paper)
    keywords, relationships, parsed_structured, local_synonyms, ontology_map, parse_diag = parse_extraction_response(response)
    _dump_parse_diagnostics(parse_diag, keywords, ontology_map, paper)
    keywords_raw = list(keywords)

    keywords = [_strip_trailing_paren_label(kw) for kw in keywords]
    ontology_map = _ontology_strip_keys_like_keywords(ontology_map)

    if local_synonyms:
        sorted_syns = sorted(local_synonyms.items(), key=lambda x: len(x[0]), reverse=True)

        clean_keywords = []
        for kw in keywords:
            clean_kw = kw
            for abbr, full in sorted_syns:
                if abbr and isinstance(full, str) and kw.strip() == abbr.strip():
                    clean_kw = full
                    break
            if clean_kw not in clean_keywords:
                clean_keywords.append(clean_kw)

        clean_relations = []
        for rel in relationships:
            clean_rel = rel
            for abbr, full in sorted_syns:
                clean_rel = _replace_standalone_abbreviation(clean_rel, abbr, full)
            clean_relations.append(clean_rel)

        keywords = clean_keywords
        relationships = clean_relations

        for rel_item in parsed_structured:
            for field in ("source", "target"):
                value = str(rel_item.get(field, ""))
                for abbr, full in sorted_syns:
                    value = _replace_standalone_abbreviation(value, abbr, full)
                rel_item[field] = normalize_entity_name(value)

        # 同步更新 ontology_map：缩写 → 全称
        updated_onto: dict[str, str] = {}
        for entity, etype in ontology_map.items():
            replaced = entity
            for abbr, full in sorted_syns:
                if abbr and isinstance(full, str) and entity.strip() == abbr.strip():
                    replaced = full
                    break
            updated_onto[replaced] = etype
        ontology_map = updated_onto

    ontology_map = _ontology_strip_keys_like_keywords(ontology_map)

    orphans = [kw for kw in keywords if kw not in ontology_map]
    if orphans:
        logger.warning(
            "LLM 输出中 %d 个 keyword 未在 ###ONTOLOGY### 区块出现，将逐个调 LLM 强制分类: %s (论文: %s)",
            len(orphans),
            orphans[:5],
            paper["title"][:60],
        )
        dropped: set[str] = set()
        for ent in orphans:
            picked = _classify_orphan_entity_with_llm(
                client, ent, paper["title"], paper["abstract"],
            )
            if picked is None:
                dropped.add(ent)
            else:
                ontology_map[ent] = picked
        if dropped:
            keywords, relationships, ontology_map = _drop_entities_and_relations(
                keywords, relationships, ontology_map, dropped, paper["title"],
            )

    keywords, relationships, ontology_map = _repair_orphan_relationship_endpoints(
        client, keywords, relationships, ontology_map, paper,
    )

    _validate_extraction(keywords, relationships, paper["title"])
    _validate_relationship_endpoints(keywords, relationships, ontology_map, paper["title"])
    structured_relationships, rejected_relationships = finalize_structured_relationships(
        relationships,
        parsed_structured,
        ontology_map,
        paper,
    )
    return keywords_raw, keywords, relationships, structured_relationships, rejected_relationships, ontology_map


def step1_extract(client: OpenAI, papers: list[dict], progress: dict):
    progress.setdefault("completed_indices", [])
    progress.setdefault("all_keywords", {})
    progress.setdefault("all_relationships", [])
    progress.setdefault("all_structured_relationships", [])
    progress.setdefault("rejected_relationships", [])

    completed = _completed_tokens(progress)
    remaining = [p for p in papers if str(progress_slot_key(p)) not in completed]

    print(f"\n=== Step 1: 关系抽取 ===")
    print(f"  共 {len(papers)} 篇论文，已完成 {len(completed)} 篇，待处理 {len(remaining)} 篇\n")

    open(KEYWORDS_RAW_OUT, "w", encoding="utf-8").close()
    open(LLM_RAW_OUT, "w", encoding="utf-8").close()
    open(PARSE_DIAG_OUT, "w", encoding="utf-8").close()

    iterator = tqdm(remaining, desc="抽取进度", unit="篇") if HAS_TQDM else remaining

    for paper in iterator:
        (
            keywords_raw,
            keywords,
            relationships,
            structured_relationships,
            rejected_relationships,
            ontology_map,
        ) = extract_one_paper(client, paper)

        slot = progress_slot_key(paper)
        with open(KEYWORDS_RAW_OUT, "a", encoding="utf-8") as f_raw:
            f_raw.write(_keywords_raw_header_line(paper))
            for kw in keywords_raw:
                f_raw.write(f"  {kw}\n")
            f_raw.write("\n")

        entry: dict = {
            "title": paper["title"],
            "keywords": keywords,
            "ontology": ontology_map,
            "source_paper_index": paper.get("index"),
            "source_order": paper.get("source_order"),
        }
        if "run_index" in paper:
            entry["run_index"] = paper["run_index"]
        elif "run_slot" in paper:
            entry["run_slot"] = paper["run_slot"]
        if paper.get("academic_paper_id"):
            entry["academic_paper_id"] = paper["academic_paper_id"]

        progress["all_keywords"][str(slot)] = entry
        progress["all_relationships"].extend(relationships)
        progress["all_structured_relationships"].extend(structured_relationships)
        progress["rejected_relationships"].extend(rejected_relationships)
        progress["completed_indices"].append(slot)
        save_progress(progress)

        if not HAS_TQDM:
            print(f"  [slot {slot}/{len(papers)}] 完成: {paper['title'][:60]}...")

    with open(KEYWORDS_OUT, "w", encoding="utf-8") as f:
        for idx_str, info in sorted(progress["all_keywords"].items(), key=lambda x: int(x[0])):
            f.write(f"Paper {idx_str}: {info['title']}\n")
            for kw in info["keywords"]:
                f.write(f"  {kw}\n")
            f.write("\n")

    total_rel = len(progress["all_relationships"])
    total_structured = len(progress.get("all_structured_relationships") or [])
    total_rejected = len(progress.get("rejected_relationships") or [])
    with open(RELATIONS_OUT, "w", encoding="utf-8") as f_rel:
        for line in progress["all_relationships"]:
            f_rel.write(line + "\n")
    with open(STRUCTURED_RELATIONS_OUT, "w", encoding="utf-8") as f_struct:
        json.dump(progress.get("all_structured_relationships") or [], f_struct, ensure_ascii=False, indent=2)
    print(
        f"\nStep 1 完成：共收集 {total_rel} 条兼容关系语句，"
        f"{total_structured} 条结构化关系，拦截 {total_rejected} 条；"
        f"关键词 → {KEYWORDS_OUT}，关系 → {RELATIONS_OUT}，结构化关系 → {STRUCTURED_RELATIONS_OUT}"
    )


def run_extraction(
    papers_file: str | None = None,
    output_root: str | None = None,
    run_subdir: str | int | None = None,
    papers_subset: list[dict] | None = None,
    clean_run_dir: bool = False,
):
    """papers_file / output_root 若给定则覆盖模块内默认。

    run_subdir: 若给定，输出目录为 ``{OUTPUT_ROOT}/{run_subdir}/``（如 1、2、3），
    否则仍按 allocate_next_run_output_dir 自动递增子目录。
    papers_subset: 若给定，只处理这些论文，不再读盘解析，也不应用 MAX_PAPERS 截断。
    clean_run_dir: 为 True 且指定了 ``run_subdir`` 时，先删除该子目录再重建，避免旧
        ``progress.json`` 导致误跳过；默认 False，便于在同一编号目录内断点续跑。
    """
    global PAPERS_FILE, OUTPUT_ROOT
    if papers_file is not None:
        PAPERS_FILE = papers_file
    if output_root is not None:
        OUTPUT_ROOT = output_root

    base_dir = LEGACY_MODULE_DIR
    os.chdir(base_dir)

    out_root = base_dir / OUTPUT_ROOT
    if run_subdir is not None:
        run_dir = (out_root / str(run_subdir)).resolve()
        if clean_run_dir and run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = allocate_next_run_output_dir(base_dir)
    configure_run_outputs(run_dir)
    print(f"本次运行输出目录：{run_dir}")

    clear_model_cache()

    if papers_subset is not None:
        papers = papers_subset
        print(f"本次处理 {len(papers)} 篇（papers_subset，来源索引：{[p.get('index') for p in papers]}）")
    else:
        if not os.path.exists(PAPERS_FILE):
            print(f"错误：找不到输入文件 {PAPERS_FILE}")
            sys.exit(1)
        print(f"正在解析论文文件：{PAPERS_FILE}")
        papers = parse_papers(PAPERS_FILE)
        print(f"解析完成：共 {len(papers)} 篇论文")
        if MAX_PAPERS > 0:
            papers = papers[:MAX_PAPERS]
            print(f"按 MAX_PAPERS={MAX_PAPERS}，实际处理 {len(papers)} 篇")

    if OpenAI is None:
        raise RuntimeError("openai is required for live extraction; install project dependencies")
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)
    progress = load_progress()
    step1_extract(client, papers, progress)

    print("\n本批次完成！")
    print(f"  关键词文件：{KEYWORDS_OUT}")
    print(f"  关系文件：  {RELATIONS_OUT}")
    print(f"  结构化关系：{STRUCTURED_RELATIONS_OUT}")
    print("  " + format_token_usage("LLM tokens so far"))


_COMPATIBILITY_MODULES = (
    _config_module,
    _normalization_module,
    _orphan_repair_module,
    _output_store_module,
    _paper_parser_module,
    _resources_module,
    _response_parser_module,
)
_COMPATIBILITY_FORWARD_TARGETS = {
    name: tuple(module for module in _COMPATIBILITY_MODULES if hasattr(module, name))
    for name in tuple(globals())
}
_COMPATIBILITY_READ_TARGETS = {
    "PROMPT_FILE": _resources_module,
    "ONTOLOGY_FILE": _resources_module,
    "RELATION_ONTOLOGY_FILE": _normalization_module,
    "ORPHAN_PROMPTS_FILE": _resources_module,
    "_ONTOLOGY_ENTITIES_DOC": _resources_module,
    "_ORPHAN_PROMPTS_CACHE": _resources_module,
    "_TRAILING_PAREN_IN_LABEL": _normalization_module,
    "_RELATION_SURFACES_CACHE": _normalization_module,
    "_RELATION_SURFACE_KEY_CACHE": _normalization_module,
    "GENERIC_ENTITY_NAMES": _normalization_module,
}


class _LegacyCompatibilityModule(ModuleType):
    _forward_targets = _COMPATIBILITY_FORWARD_TARGETS
    _read_targets = _COMPATIBILITY_READ_TARGETS

    def __getattribute__(self, name: str) -> object:
        target = type(self)._read_targets.get(name)
        if target is not None:
            return getattr(target, name)
        return super().__getattribute__(name)

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        for target in type(self)._forward_targets.get(name, ()):
            setattr(target, name, value)


if __name__ != "__main__":
    sys.modules[__name__].__class__ = _LegacyCompatibilityModule


if __name__ == "__main__":
    run_extraction()
