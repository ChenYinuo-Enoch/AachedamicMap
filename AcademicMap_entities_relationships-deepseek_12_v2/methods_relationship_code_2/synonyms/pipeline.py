

import json
import logging
import os
import random
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import yaml

from . import detector as synonym_detector
from .detector import detect_synonyms as _detect_synonyms

from .normalization import (
    _apply_synonym_map,
    _apply_synonym_map_string,
    _build_surface_synonym_map,
    _pre_normalize_rels,
    _resolve_transitive,
    _surface_canonical_score,
    _surface_key,
)
from ..resources import resource_path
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


LEGACY_MODULE_DIR = Path(__file__).resolve().parents[1]

# ──────────────────────────────────────────────
# 配置
# ──────────────────────────────────────────────
OLLAMA_BASE_URL = "https://api.deepseek.com"
OLLAMA_API_KEY = ""
MODEL_NAME = "deepseek-v4-pro"
EMBEDDING_MODEL_NAME = "mxbai-embed-large"
EMBEDDING_BASE_URL = "http://localhost:11434/v1"
EMBEDDING_API_KEY = "ollama"

# 含 progress.json 的目录（相对本脚本所在目录），须由 Step1 或其它方式事先生成
STEP2_RUN_DIR = "output_v0/1"

KEYWORDS_OUT = "keywords.txt"
KEYWORDS_RAW_OUT = "keywords_raw.txt"
RELATIONS_OUT = "relationships.txt"
KEYWORDS_GLOBAL_OUT = "keywords_global.txt"
PROGRESS_FILE = "progress.json"
SYNONYM_MAP_OUT = "synonym_map.json"

ENTITY_BATCH_SIZE = 300
SYNONYM_PASSES = 3
MAX_RETRIES = 7
RETRY_BASE_DELAY = 2.0
RETRY_MAX_DELAY = 60.0
RETRY_JITTER = True
REQUEST_TIMEOUT = 300
LOG_FILE = "extract_errors.log"

_KV_CACHE_TIMING = KVCacheTiming()

try:
    from openai import OpenAI
except ImportError:
    print("缺少 openai 库，请先执行：pip install openai")
    sys.exit(1)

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

synonym_detector.configure(
    model_name=MODEL_NAME,
    embedding_model_name=EMBEDDING_MODEL_NAME,
    max_retries=MAX_RETRIES,
    retry_base_delay=RETRY_BASE_DELAY,
    retry_max_delay=RETRY_MAX_DELAY,
    retry_jitter=RETRY_JITTER,
    request_timeout=REQUEST_TIMEOUT,
)

# 平局优先级由 ontology_entities.yaml 的 entity_type_tie_break_priority 提供（见 _entity_type_tie_break_priority()）
_ENTITY_TYPE_TIE_PRIORITY_CACHE: tuple[str, ...] | None = None

_ENTITY_TYPE_TIE_SYSTEM_PROMPT = """You classify academic keywords into ontology entity types.
Reply with exactly one line:
ENTITY_TYPE: <TypeName>
<TypeName> MUST be copied verbatim from the candidate list given by the user (same spelling and capitalization).
Do not add explanations."""

def _entity_type_tie_break_priority() -> tuple[str, ...]:
    """实体类型平局时的消解顺序（与 ``ontology_entities.yaml`` 中 ``entity_type_tie_break_priority`` 一致）。

    若省略该字段，则使用 ``entity_types`` 的键顺序。
    YAML 完全无法读取时抛 ``RuntimeError``——不再用 ``Unknown`` 等兜底常量。
    """
    global _ENTITY_TYPE_TIE_PRIORITY_CACHE
    if _ENTITY_TYPE_TIE_PRIORITY_CACHE is not None:
        return _ENTITY_TYPE_TIE_PRIORITY_CACHE

    path = resource_path("ontology_entities.yaml")
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except OSError as e:
        raise RuntimeError(
            f"读取 ontology_entities.yaml 失败，无法获取实体类型平局顺序：{e}"
        ) from e

    explicit = data.get("entity_type_tie_break_priority")
    entity_keys = list((data.get("entity_types") or {}).keys())

    if isinstance(explicit, list) and explicit:
        _ENTITY_TYPE_TIE_PRIORITY_CACHE = tuple(str(x) for x in explicit)
    elif entity_keys:
        _ENTITY_TYPE_TIE_PRIORITY_CACHE = tuple(entity_keys)
    else:
        raise RuntimeError(
            "ontology_entities.yaml 既未定义 entity_type_tie_break_priority，"
            "也未定义 entity_types，无法确定合法实体类型集合"
        )

    return _ENTITY_TYPE_TIE_PRIORITY_CACHE


_ONTOLOGY_DEFS_CACHE: dict[str, str] | None = None


def _load_entity_type_definition_snippets() -> dict[str, str]:
    """从 ontology_entities.yaml 读取各类型的 definition 文本（短缓存）。"""
    global _ONTOLOGY_DEFS_CACHE
    if _ONTOLOGY_DEFS_CACHE is not None:
        return _ONTOLOGY_DEFS_CACHE
    path = resource_path("ontology_entities.yaml")
    out: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        et = data.get("entity_types") or {}
        for name, entry in et.items():
            if isinstance(entry, dict):
                d = (entry.get("definition") or "").strip()
                d = " ".join(d.split())
                if d:
                    out[name] = d[:500]
    except OSError as e:
        logger.warning("读取 ontology_entities.yaml 失败，平局提示词将不含定义：%s", e)
    _ONTOLOGY_DEFS_CACHE = out
    return out


def _deterministic_entity_type_tie_break(candidates: list[str]) -> str:
    pri_order = _entity_type_tie_break_priority()
    pri = {n: i for i, n in enumerate(pri_order)}
    return min(candidates, key=lambda x: (pri.get(x, len(pri_order)), x))


def _build_entity_type_tie_definitions_block(candidates: list[str]) -> str:
    defs = _load_entity_type_definition_snippets()
    lines: list[str] = []
    for c in sorted(set(candidates)):
        if c in defs:
            lines.append(f"- {c}: {defs[c]}")
        else:
            lines.append(f"- {c}: (no schema definition loaded)")
    return "\n".join(lines) if lines else "(none)"


def _parse_entity_type_choice(raw_output: str, candidates: list[str]) -> str | None:
    """从 LLM 输出中解析候选类型之一（verbatim）。"""
    cleaned = clean_reasoning_output(raw_output)

    m = re.search(r"ENTITY_TYPE:\s*(.+)", cleaned, re.IGNORECASE | re.MULTILINE)
    tail = (m.group(1).strip() if m else "").strip().strip('"\'').strip("`")
    tail = re.sub(r"^\*\*|\*\*$", "", tail).strip()

    cand_sorted = sorted(set(candidates), key=len, reverse=True)
    if tail:
        if tail in candidates:
            return tail
        for cand in cand_sorted:
            if tail == cand or tail.endswith(cand):
                return cand
        first = tail.split()[0].strip("`*") if tail.split() else ""
        if first in candidates:
            return first

    cl = cleaned.strip()
    for cand in cand_sorted:
        if re.search(rf"\b{re.escape(cand)}\b", cl):
            return cand
    return None


def _resolve_entity_type_tie_with_llm(
    client: OpenAI,
    entity: str,
    candidates: list[str],
) -> str:
    """票数平局时用 LLM 选出一个类型；失败则退回确定性规则。"""
    c_sorted = sorted(set(candidates))
    cand_lines = "\n".join(f"  - {c}" for c in c_sorted)
    defs_block = _build_entity_type_tie_definitions_block(c_sorted)
    user_msg = (
        f'Keyword / entity (verbatim): "{entity}"\n\n'
        f"The following types received equal votes across papers:\n{cand_lines}\n\n"
        f"Reference definitions:\n{defs_block}\n\n"
        f"Choose exactly ONE type from the tied list that best fits this keyword.\n\n"
        f"Reply with exactly one line:\nENTITY_TYPE: <verbatim candidate>"
    )

    fallback = _deterministic_entity_type_tie_break(c_sorted)
    record_logical_request()
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            record_http_attempt(retry=attempt > 1)
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": _ENTITY_TYPE_TIE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0,
                top_p=1,
                seed=42,
                extra_body={"top_k": 1},
                max_tokens=256,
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
            picked = _parse_entity_type_choice(clean_reasoning_output(raw_output), c_sorted)
            if picked is not None:
                record_request_success()
                logger.info(
                    "实体类型平局已由 LLM 消解：%r → %r（候选 %s）",
                    entity,
                    picked,
                    c_sorted,
                )
                return picked
            logger.warning(
                "实体类型平局 LLM 输出无法解析 (attempt %d/%d)：entity=%r raw=%r",
                attempt,
                MAX_RETRIES,
                entity,
                raw_output[:300],
            )
        except Exception as e:
            logger.warning(
                "实体类型平局 LLM 调用异常 (attempt %d/%d)：entity=%r err=%s",
                attempt,
                MAX_RETRIES,
                entity,
                e,
            )
            if attempt < MAX_RETRIES:
                jitter = random.uniform(0, 1) if RETRY_JITTER else 0
                delay = min(RETRY_BASE_DELAY * (2 ** (attempt - 1)) + jitter, RETRY_MAX_DELAY)
                time.sleep(delay)

    record_request_failure()
    logger.warning(
        "实体类型平局 LLM 多次失败，使用确定性兜底：entity=%r → %r（候选 %s）",
        entity,
        fallback,
        c_sorted,
    )
    return fallback


def configure_run_outputs(run_dir: Path, progress_file: Path | None = None) -> None:
    """将本次运行所有产物路径指向 run_dir，并重配日志文件 Handler。

    progress_file：Step 1 状态文件路径；默认 run_dir/progress.json（文件名可自定时传入绝对或相对路径）。"""
    global KEYWORDS_OUT, KEYWORDS_RAW_OUT, RELATIONS_OUT, KEYWORDS_GLOBAL_OUT, PROGRESS_FILE, LOG_FILE, SYNONYM_MAP_OUT
    KEYWORDS_OUT = str(run_dir / "keywords.txt")
    KEYWORDS_RAW_OUT = str(run_dir / "keywords_raw.txt")
    RELATIONS_OUT = str(run_dir / "relationships.txt")
    KEYWORDS_GLOBAL_OUT = str(run_dir / "keywords_global.txt")
    pf = (run_dir / "progress.json") if progress_file is None else progress_file
    PROGRESS_FILE = str(pf.resolve())
    LOG_FILE = str(run_dir / "extract_errors.log")
    SYNONYM_MAP_OUT = str(run_dir / "synonym_map.json")
    for h in list(logger.handlers):
        if isinstance(h, logging.FileHandler):
            logger.removeHandler(h)
            h.close()
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.WARNING)
    fh.setFormatter(_fmt)
    logger.addHandler(fh)




def reset_kv_cache_timing_stats() -> None:
    _KV_CACHE_TIMING.reset()


def get_kv_cache_timing_stats() -> dict:
    return _KV_CACHE_TIMING.snapshot()


def clear_model_cache():
    """清除当前模型的 KV 缓存：通过 Ollama 原生接口 keep_alive=0 卸载模型。"""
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
            f"[TIMER DETAIL] 清空 KV Cache [entities_synonym]: "
            f"{elapsed:.2f} 秒 | success={success}",
            flush=True,
        )


def load_progress() -> dict:
    """加载 progress.json"""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed_indices": [], "all_keywords": {}, "all_relationships": []}


def _collect_entities(progress: dict) -> list[str]:
    """从 Step 1 提取的关键词中收集所有去重实体名"""
    entity_set = set()
    for info in progress["all_keywords"].values():
        for kw in info["keywords"]:
            kw = kw.strip()
            if kw:
                entity_set.add(kw)
    return sorted(entity_set)


def _collect_entities_by_type(
    progress: dict,
    client: OpenAI | None = None,
    query_entities: set[str] | None = None,
    existing_entity_type_map: dict[str, str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """从 Step 1 关键词中收集实体，按类型分组。

    投票规则：
    - 同一实体若在多篇论文里被打了不同类型，取出现次数最多的那一个；
    - 票数并列：传入 ``client`` 时调 LLM 从并列候选中选一项；否则按
      ``entity_type_tie_break_priority`` 做确定性兜底。
    - 若某实体在所有论文里都没 ontology 类型（投票为空）：调 LLM 从全部合法
      类型中强制选一个；LLM 失败再用 ``entity_type_tie_break_priority[0]`` 兜底。
      不再使用 "Unknown" 兜底常量。

    Returns:
        (entities_by_type, entity_type_map)
        - entities_by_type: 按类型名分组的列表（类型名来自 ontology）
        - entity_type_map:  {"NeRF": "Method", "COCO": "Benchmark", ...}
    """
    from collections import Counter, defaultdict

    type_votes: dict[str, Counter] = defaultdict(Counter)
    all_entities: set[str] = set()

    for info in progress["all_keywords"].values():
        ontology = info.get("ontology") or {}
        for kw in info.get("keywords", []):
            kw = kw.strip()
            if not kw:
                continue
            all_entities.add(kw)
            etype = ontology.get(kw)
            if etype:
                type_votes[kw][etype] += 1

    valid_types = sorted(_entity_type_tie_break_priority())
    entity_type_map: dict[str, str] = {}
    entities_by_type: dict[str, list[str]] = defaultdict(list)
    query_set = (
        {str(value) for value in query_entities}
        if query_entities is not None
        else None
    )
    frozen_types = {
        str(key): str(value)
        for key, value in (existing_entity_type_map or {}).items()
        if str(key) and str(value)
    }

    for entity in all_entities:
        if query_set is not None and entity in frozen_types:
            etype = frozen_types[entity]
            entity_type_map[entity] = etype
            entities_by_type[etype].append(entity)
            continue
        votes = type_votes.get(entity)
        if votes:
            ranked = votes.most_common()
            max_count = ranked[0][1]
            tied_types = [t for t, c in ranked if c == max_count]

            if len(tied_types) == 1:
                etype = tied_types[0]
            elif client is not None and (
                query_set is None or entity in query_set
            ):
                etype = _resolve_entity_type_tie_with_llm(client, entity, tied_types)
            else:
                etype = _deterministic_entity_type_tie_break(tied_types)
        else:
            logger.warning(
                "实体 %r 在所有论文中均无 ontology 类型，调 LLM 从全部合法类型中强制分类",
                entity,
            )
            if client is not None and (
                query_set is None or entity in query_set
            ):
                etype = _resolve_entity_type_tie_with_llm(client, entity, valid_types)
            else:
                etype = _deterministic_entity_type_tie_break(valid_types)

        entity_type_map[entity] = etype
        entities_by_type[etype].append(entity)

    for etype in entities_by_type:
        entities_by_type[etype].sort()

    return dict(entities_by_type), entity_type_map




_SURFACE_HYPHENS = str.maketrans({
    "‐": "-",
    "‑": "-",
    "‒": "-",
    "–": "-",
    "—": "-",
    "−": "-",
})








def _build_synonym_map(
    client: OpenAI,
    entities: list[str],
    embedding_client: OpenAI | None = None,
    entity_type: str = "",
    query_entities: set[str] | None = None,
    existing_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """多轮迭代建立全局同义词映射表。"""
    surface_map = _build_surface_synonym_map(entities)
    queries = {str(value) for value in query_entities or set() if str(value)}
    incremental = query_entities is not None
    if incremental:
        surface_map = {
            variant: canonical
            for variant, canonical in surface_map.items()
            if variant in queries or canonical in queries
        }
    if surface_map:
        print(f"  表层规范化直判同义词映射: {len(surface_map)} 条")
    accumulated_map: dict[str, str] = dict(existing_map or {})
    accumulated_map.update(surface_map)
    resolved_existing = _resolve_transitive(accumulated_map)
    current_entities = sorted(
        {
            resolved_existing.get(entity, entity)
            for entity in entities
        }
    )
    original_non_queries = set(entities) - queries
    canonical_non_queries = {
        resolved_existing.get(entity, entity) for entity in original_non_queries
    }
    current_queries = {
        resolved_existing.get(entity, entity)
        for entity in queries
        if resolved_existing.get(entity, entity) not in canonical_non_queries
    }
    if incremental and not current_queries:
        return _resolve_transitive(accumulated_map)

    for pass_no in range(1, SYNONYM_PASSES + 1):
        is_final = (pass_no == SYNONYM_PASSES)

        if is_final:
            print(f"\n  【第 {pass_no} 轮——最终轮】共 {len(current_entities)} 个规范名，一次性全部发送")
            pass_map = _detect_synonyms(
                client,
                current_entities,
                1,
                1,
                embedding_client=embedding_client,
                entity_type=entity_type,
                query_entities=current_queries if incremental else None,
            )
            print(f"  最终轮完成，发现跨批次映射: {len(pass_map)} 条")
        else:
            batches = [current_entities[i:i + ENTITY_BATCH_SIZE]
                       for i in range(0, len(current_entities), ENTITY_BATCH_SIZE)]
            print(f"\n  【第 {pass_no} 轮】共 {len(current_entities)} 个实体，分 {len(batches)} 批")
            pass_map: dict[str, str] = {}
            iterator = tqdm(enumerate(batches, 1), total=len(batches),
                            desc=f"第{pass_no}轮", unit="批") if HAS_TQDM else enumerate(batches, 1)
            for batch_no, batch in iterator:
                batch_map = _detect_synonyms(
                    client,
                    batch,
                    batch_no,
                    len(batches),
                    embedding_client=embedding_client,
                    entity_type=entity_type,
                    query_entities=current_queries if incremental else None,
                )
                pass_map.update(batch_map)
                if not HAS_TQDM:
                    print(f"  第 {pass_no} 轮批次 {batch_no}/{len(batches)} 完成，"
                          f"当前轮映射条目数: {len(pass_map)}")

        for variant in list(accumulated_map):
            accumulated_map[variant] = pass_map.get(accumulated_map[variant], accumulated_map[variant])
        for variant, canonical in pass_map.items():
            if variant != canonical:
                accumulated_map.setdefault(variant, canonical)

        if incremental:
            current_queries = {
                pass_map.get(entity, entity)
                for entity in current_queries
                if pass_map.get(entity, entity) not in canonical_non_queries
            }
            if not current_queries:
                break

        if is_final:
            break

        mapped_variants = set(pass_map.keys())
        surviving = (set(current_entities) - mapped_variants) | set(pass_map.values())
        new_canonicals = sorted(surviving)
        print(f"  第 {pass_no} 轮完成，实体数从 {len(current_entities)} 压缩至 {len(new_canonicals)}")

        if len(new_canonicals) == 0 or len(new_canonicals) >= len(current_entities):
            print("  实体集合未变化，跳过内容相同的最终轮")
            break
        current_entities = new_canonicals

    final_map = _resolve_transitive(accumulated_map)
    print(f"\n  全部 {SYNONYM_PASSES} 轮迭代完成：共 {len(final_map)} 条全局同义词映射")
    return final_map


_SELF_DUP_PAREN = re.compile(r'([\w][\w\s\-/:.]+?)\s+\(\1\)', re.IGNORECASE)
_NESTED_PAREN = re.compile(r'([\w][\w\s\-/:.]+?) \(\1 \(([^)]+)\)\)')
_INLINE_PAREN = re.compile(r'\s+\([^).\n]{1,30}\)')










def step2_synonym_replace(
    client: OpenAI,
    progress: dict,
    embedding_client: OpenAI | None = None,
    *,
    query_entities: set[str] | None = None,
    existing_synonym_map: dict[str, str] | None = None,
    existing_entity_type_map: dict[str, str] | None = None,
):
    """Step 2：全局同义词消解
    阶段一：从 Step 1 关键词中提取所有实体（按类型分组），建立全局映射表
    阶段二：用映射表对所有关系语句做字符串替换
    """
    all_rels = progress["all_relationships"]
    if not all_rels:
        print("\nStep 2: 无关系语句可处理，跳过")
        return

    print(f"\n=== Step 2: 全局同义词消解 ===")
    print(f"  共 {len(all_rels)} 条关系语句\n")

    entities_by_type, entity_type_map = _collect_entities_by_type(
        progress,
        client,
        query_entities=query_entities,
        existing_entity_type_map=existing_entity_type_map,
    )
    total_entities = sum(len(v) for v in entities_by_type.values())
    print(f"  共 {total_entities} 个实体，按类型分组：")
    for etype, ents in entities_by_type.items():
        print(f"    [{etype}] {len(ents)} 个")

    all_type_entities = sorted({entity for ents in entities_by_type.values() for entity in ents})
    frozen_existing_map: dict[str, str] = dict(existing_synonym_map or {})
    synonym_map: dict[str, str] = dict(frozen_existing_map)
    surface_map = _build_surface_synonym_map(all_type_entities)
    if query_entities is not None:
        queries = {str(value) for value in query_entities}
        surface_map = {
            variant: canonical
            for variant, canonical in surface_map.items()
            if variant in queries or canonical in queries
        }
    synonym_map.update(surface_map)
    if synonym_map:
        print(f"\n  全局表层规范化映射：{len(synonym_map)} 条")

    for etype, type_entities in entities_by_type.items():
        if len(type_entities) < 2:
            print(f"\n  [{etype}] 仅 {len(type_entities)} 个实体，跳过同义词检测")
            continue
        print(f"\n  ===== 处理 [{etype}] 类型，共 {len(type_entities)} 个实体 =====")
        type_map = _build_synonym_map(
            client,
            type_entities,
            embedding_client=embedding_client,
            entity_type=etype,
            query_entities=(
                {entity for entity in type_entities if entity in query_entities}
                if query_entities is not None
                else None
            ),
            existing_map=synonym_map,
        )
        synonym_map.update(type_map)

    # Incremental runs may append mappings for new names, but the released
    # alias decisions are immutable. This prevents a newly arrived name from
    # rewriting any old alias-to-canonical entry indirectly.
    if query_entities is not None:
        synonym_map.update(frozen_existing_map)

    # 同义词替换后，类型跟着 canonical 走（若 canonical 暂无类型，沿用 variant 的类型）
    for variant, canonical in synonym_map.items():
        if canonical not in entity_type_map and variant in entity_type_map:
            entity_type_map[canonical] = entity_type_map[variant]

    print(f"\n  映射表建立完成：共 {len(synonym_map)} 条同义词映射")

    with open(SYNONYM_MAP_OUT, "w", encoding="utf-8") as f:
        json.dump(synonym_map, f, ensure_ascii=False, indent=2)
    print(f"  映射表已保存至 {SYNONYM_MAP_OUT}")

    print(f"\n  预规范化：清理关系语句中实体名的括号注释...")
    normalized = _pre_normalize_rels(all_rels)
    removed = sum(1 for a, b in zip(all_rels, normalized) if a != b)
    print(f"  清理完成：{removed} 条语句被规范化")

    print(f"\n  正在对 {len(normalized)} 条语句应用映射表...")
    standardized = _apply_synonym_map(normalized, synonym_map)

    with open(RELATIONS_OUT, "w", encoding="utf-8") as f:
        for line in standardized:
            f.write(line + "\n")

    print(f"  Step 2 完成：{len(standardized)} 条关系语句已保存至 {RELATIONS_OUT}")

    print(f"\n  正在写出全局标准化关键词（与 relationships 使用同一套预规范化 + 映射）...")
    with open(KEYWORDS_GLOBAL_OUT, "w", encoding="utf-8") as f_kw:
        for idx_str, info in sorted(progress["all_keywords"].items(), key=lambda x: int(x[0])):
            f_kw.write(f"Paper {idx_str}: {info['title']}\n")
            seen_lower: set[str] = set()
            for kw in info["keywords"]:
                kw_orig = kw.strip()
                kw_norm = _pre_normalize_rels([kw_orig])[0]
                kw_std = _apply_synonym_map_string(kw_norm, synonym_map)
                klow = kw_std.lower()
                if klow in seen_lower:
                    continue
                seen_lower.add(klow)
                etype = (
                    entity_type_map.get(kw_std)
                    or entity_type_map.get(kw_orig)
                    or ""
                )
                label = f" [{etype}]" if etype else ""
                f_kw.write(f"  {kw_std}{label}\n")
            f_kw.write("\n")
    print(f"  标准化关键词已保存至 {KEYWORDS_GLOBAL_OUT}")


def run_entities_synonym(
    progress_json: str | Path,
    *,
    query_entities: set[str] | None = None,
    existing_synonym_map: dict[str, str] | None = None,
    existing_entity_type_map: dict[str, str] | None = None,
) -> None:
    """对指定的 progress 状态文件执行 Step 2（功能与原先一致）。

    :param progress_json: progress 文件的路径（任意合法文件名）；解析为绝对路径后必须存在。
        输出文件（synonym_map.json、keywords_global.txt、relationships.txt、extract_errors.log）
        写在 progress 文件所在目录下。
    """
    progress_path = Path(progress_json).expanduser().resolve()
    if not progress_path.is_file():
        print(f"错误：找不到 progress 文件: {progress_path}")
        sys.exit(1)

    run_dir = progress_path.parent
    configure_run_outputs(run_dir, progress_path)
    print(f"Step 2 输入文件：{progress_path}")
    print(f"Step 2 产物目录：{run_dir.resolve()}")

    clear_model_cache()

    progress = load_progress()
    if "all_keywords" not in progress or "all_relationships" not in progress:
        print(f"错误：文件缺少 all_keywords 或 all_relationships: {PROGRESS_FILE}")
        sys.exit(1)

    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)
    embedding_client = OpenAI(base_url=EMBEDDING_BASE_URL, api_key=EMBEDDING_API_KEY)
    step2_synonym_replace(
        client,
        progress,
        embedding_client=embedding_client,
        query_entities=query_entities,
        existing_synonym_map=existing_synonym_map,
        existing_entity_type_map=existing_entity_type_map,
    )

    print("\nStep 2 全部完成！")
    print(f"  同义词表：{SYNONYM_MAP_OUT}")
    print(f"  关键词（全局替换后）：{KEYWORDS_GLOBAL_OUT}")
    print(f"  关系文件：{RELATIONS_OUT}")
    print("  " + format_token_usage("LLM tokens so far"))


def main():
    base_dir = LEGACY_MODULE_DIR
    os.chdir(base_dir)

    if len(sys.argv) > 1:
        arg = Path(sys.argv[1]).expanduser()
        progress_path = arg.resolve() if arg.is_absolute() else (Path.cwd() / arg).resolve()
    else:
        run_dir = (base_dir / STEP2_RUN_DIR).resolve()
        if not run_dir.is_dir():
            print(f"错误：STEP2_RUN_DIR 不是有效目录: {run_dir}")
            sys.exit(1)
        progress_path = (run_dir / "progress.json").resolve()

    run_entities_synonym(progress_path)


if __name__ == "__main__":
    main()
