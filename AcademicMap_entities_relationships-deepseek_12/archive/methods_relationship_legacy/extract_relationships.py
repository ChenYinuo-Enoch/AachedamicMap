

from __future__ import annotations

import json
import logging
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

# ──────────────────────────────────────────────
# 配置区（按需修改）
# ──────────────────────────────────────────────
OLLAMA_BASE_URL   = "http://localhost:11434/v1"   # Ollama OpenAI 兼容接口地址
OLLAMA_API_KEY    = "ollama"                       # Ollama 不需要真实 key，随意填写
MODEL_NAME        = "deepseek-r1:32b"              # 模型名称

PAPERS_FILE       = "cvpr2025_2871papers.txt"      # 输入论文文件
OUTPUT_ROOT       = "output"                       # 每次运行递增子目录 output/1, output/2, ...
KEYWORDS_OUT      = "keywords.txt"                 # 关键词输出文件（main 中会改到本次运行子目录）
KEYWORDS_RAW_OUT  = "keywords_raw.txt"             # LLM 原始关键词输出文件（未经任何后处理）
RELATIONS_OUT     = "relationships.txt"            # 关系语句输出文件（标准化后）
PROGRESS_FILE     = "progress.json"                # 断点进度文件
SYNONYM_MAP_OUT   = "synonym_map.json"             # 全局同义词映射（Step 2）

ENTITY_BATCH_SIZE  = 300    # 每批送给模型做同义词分组的实体数量
SYNONYM_PASSES     = 3      # 同义词消解迭代轮数：前 N-1 轮分批输入，最后一轮全部一次性输入
MAX_RETRIES        = 7      # 单次 API 调用最大重试次数（graphrag 默认 7）
RETRY_BASE_DELAY   = 2.0    # 指数退避基础延迟秒数（graphrag: exponential_backoff）
RETRY_MAX_DELAY    = 60.0   # 指数退避最大延迟秒数
RETRY_JITTER       = True   # 重试延迟加随机抖动，防止惊群（graphrag 默认 True）
REQUEST_TIMEOUT    = 300    # 请求超时秒数（32B 模型推理较慢，建议 300s+）
LOG_FILE           = "extract_errors.log"  # 错误日志文件（main 中会改到本次运行子目录）

# 同义词映射规则（基于人工核查）
# 1) 明确禁止的错误映射（variant -> canonical）
BLOCKED_SYNONYM_PAIRS = {
    ("adapter", "ip-adapter"),
    ("cmamba", "mamba"),
    ("imamba", "mamba"),
}

# 2) 强制规范名（无论模型返回何种大小写/连字符变体）
# 注意：规范名不含括号缩写后缀，与 _pre_normalize_rels 剥离括号后的形式保持一致，
# 避免同一实体在图谱中出现「有括号」和「无括号」两个节点。
FORCED_CANONICAL = {
    "ffn": "Feed-Forward Network",
    "moe": "Mixture-of-Experts",
    "freemcg": "Derivative-Free Diffusion Manifold-Constrained Gradient",
    "ip adapter": "IP-Adapter",
    "ip-adapter": "IP-Adapter",
    "ipadapter": "IP-Adapter",
}
# ──────────────────────────────────────────────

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

# 初始化日志（同时输出到控制台和日志文件）
logger = logging.getLogger("extract")
logger.setLevel(logging.DEBUG)
_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
# 文件处理器：记录 WARNING 及以上级别
if not logger.handlers:
    _fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    _fh.setLevel(logging.WARNING)
    _fh.setFormatter(_fmt)
    logger.addHandler(_fh)
    # 控制台处理器：记录 INFO 及以上级别
    _ch = logging.StreamHandler()
    _ch.setLevel(logging.INFO)
    _ch.setFormatter(_fmt)
    logger.addHandler(_ch)


def allocate_next_run_output_dir(base_dir: Path) -> Path:
    """在 base_dir/output 下创建递增数字子目录（1, 2, 3…），忽略非纯数字子目录名。"""
    out_root = base_dir / OUTPUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    max_n = 0
    for p in out_root.iterdir():
        if p.is_dir() and p.name.isdigit():
            try:
                max_n = max(max_n, int(p.name))
            except ValueError:
                pass
    run_dir = out_root / str(max_n + 1)
    run_dir.mkdir(parents=False)
    return run_dir


def configure_run_outputs(run_dir: Path) -> None:
    """将本次运行所有产物路径指向 run_dir，并重配日志文件 Handler。"""
    global KEYWORDS_OUT, KEYWORDS_RAW_OUT, RELATIONS_OUT, PROGRESS_FILE, LOG_FILE, SYNONYM_MAP_OUT
    KEYWORDS_OUT = str(run_dir / "keywords.txt")
    KEYWORDS_RAW_OUT = str(run_dir / "keywords_raw.txt")
    RELATIONS_OUT = str(run_dir / "relationships.txt")
    PROGRESS_FILE = str(run_dir / "progress.json")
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


# ──────────────────────────────────────────────
# Prompt 模板
# ──────────────────────────────────────────────

EXTRACTION_SYSTEM_PROMPT = """You are an expert assistant for extracting relationships between scientific concepts and methods. Given an article's title and abstract, your task is to:

## 1. Core Method Keyword Extraction
- Extract only **core method/technique/model keywords** that are explicitly named in the title or abstract.
- **Strictly exclude** non-method vocabulary such as: research objects, application scenarios, datasets, evaluation metrics, experimental results, and generic academic terms (e.g., "propose", "challenge", "performance").
- **Strictly exclude generic/ubiquitous techniques** that are NOT specific contributions of this paper: standard optimization algorithms (e.g., "backpropagation", "stochastic gradient descent", "Adam"), common training tricks (e.g., "weight decay", "data augmentation", "dropout"), evaluation benchmarks/datasets (e.g., "PASCAL VOC", "nuScenes", "Cityscapes"), and overly broad categories (e.g., "deep neural networks", "image classification", "feature maps"). Only extract methods/techniques that the paper specifically names, proposes, or builds upon.
- **Use one canonical form per entity**: if both a full name and an abbreviation appear, extract the **full name** as the keyword; if only one explicit form appears, extract that exact explicit form. Use the same canonical form consistently throughout this paper.
- **Preserve numeric prefixes exactly**: Always include leading numbers in method names exactly as written (e.g., "3D Gaussian Splatting", "2D attention", "3DGS", "4D radar"). Never drop or abbreviate leading digits.
- **Preserve hyphens and capitalisation**: Copy method names verbatim as they appear in the text (e.g., "IP-Adapter", "NeRF", "cMamba", "iMamba").
- **No overlapping extraction from the same span**: For each textual span, extract only the longest explicitly named method phrase that refers to a single entity. Do not extract subphrases or nested fragments from the same span.
- **Do not infer missing entities**: Do not add a target method B just because another method A is described as improving it. Only include entities that are explicitly named in the title or abstract.

## 2. Relationship Construction
- Construct relationship statements **only when the title or abstract explicitly states a relationship between two named methods**.
- Each statement must be a **single, concise sentence** in the form **"Subject Verb Object."** (with a period).
- **Entity name form**: Use the same canonical form established in the keyword list for both subject and object. Do not switch between abbreviation and full name inside relationships.
- **Preferred verbs** — choose the most precise verb that matches the text:
  - `uses` / `applies` — when A leverages B as a component or tool
  - `incorporates` / `integrates` — when A explicitly embeds B inside it
  - `extends` / `builds upon` — when A is a variant or extension of B
  - `improves upon` / `replaces` — when A is explicitly designed to overcome limitations of B
  - `combines` — when A merges two distinct methods B and C
  - `enables` / `achieves` — when A's use of B makes a specific outcome possible
- **Relationship direction**: Verbs must reflect the actual direction. If framework A contains sub-technique B, write "A uses B" — NOT "B uses A". If the paper explicitly states it overcomes/replaces B, write "A improves upon B".
- **Include "improves upon" relationships only when explicit**: If the abstract explicitly says the proposed method addresses limitations of, overcomes, or outperforms a named prior technique, generate an "improves upon" sentence for that pair. Do not infer such a relation from vague wording.
- Base the relationship strictly on the original text; do not infer or add information not present.
- Exclude any context about background, research problems, or experimental outcomes.

## 3. Output Format (For Easy File Separation)
- **First**, output a line with `###KEYWORDS###` as the marker for the beginning of the keyword section.
- **Next**, output the list of extracted core method keywords (verbatim as extracted), **one keyword per line**.
- **Then**, output a line with `###RELATIONSHIPS###` as the marker for the beginning of the relationship section.
- **Next**, output the relationship statements, **one per line**.
- **Finally**, output a line with `###SYNONYMS###` and then **one** JSON object only (no markdown code fences, no commentary). Keys are **short forms / acronyms** that appear in this paper's title or abstract; values are their **full explicit names** as stated in the same title or abstract. Example: {"ViT": "Vision Transformer"}.
  - **ONLY** abbreviation ↔ full-name pairs for the **same** entity in **this** paper. Do **not** merge two distinct full method names as "synonyms". Do **not** output cross-paper or free-form semantic aliases here—those are handled elsewhere.
  - If there is nothing to map, output exactly `{}`.
- Aside from the three markers, keyword lines, relationship lines, and the single JSON under `###SYNONYMS###`, do not output numbering, bullets, or explanations."""


SYNONYM_MAP_SYSTEM_PROMPT = """You are an entity standardization assistant for a **corpus of many** computer-science papers.
You receive a deduplicated list of entity names extracted as keywords from Step 1.

## Context
Within **each single paper**, acronyms and short forms have **already** been aligned to full names. Your job is **only** to merge names that are **the same real-world method or technique** but appear under **different surface forms across papers** (cross-paper semantic / naming aliases), **not** abbreviation expansion.

## STRICTLY FORBIDDEN
1. Any pair where one string is an acronym or abbreviation of the other (e.g., "ViT" → "Vision Transformer", "CLIP" → "Contrastive Language-Image Pre-training", "BN" → "Batch Normalization"). These are **never** global merges here.
2. A generic/common word merged with a specific named method (e.g., "adapter" and "IP-Adapter").
3. Distinct sub-variants or sub-modules merged with their base method (e.g., "cMamba" and "Mamba").
4. Hypernym/hyponym or related-but-distinct concepts (e.g., "ViT" and "Transformer" as equivalences).
5. Process/stage labels merged with module/component names (e.g., "feature extraction" vs "feature extractor").

## ALLOWED (be conservative)
1. **Case and trivial formatting** variants of the **same** token (e.g., "nerf", "NeRF", "NERF" → "NeRF").
2. **Same method, different established names** across the literature when you are confident they denote one entity (e.g., minor hyphenation or spacing: "IP-Adapter" vs "IP Adapter" **only if** clearly the same published object).
3. **Very minor** orthographic variants of the **same** long name (same words, different casing or hyphen), not expansions of an acronym.

## Canonical form
For each allowed group, choose the most complete, unambiguous, well-cased name as canonical. Only output entries where variant and canonical differ.

## Output Format
Output a single valid JSON object only. No markdown fences, no explanation:
{"variant1": "canonical1", "variant2": "canonical1", ...}
If no merges apply, output: {}"""


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────

def parse_papers(filepath: str) -> list[dict]:
    """将论文文件解析为 [{'index': int, 'title': str, 'abstract': str}, ...] 列表"""
    separator = "=" * 80
    papers = []
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    blocks = content.split(separator)
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # 提取论文编号、标题、摘要
        idx_match  = re.search(r"^Paper\s+(\d+)", block, re.MULTILINE)
        title_match = re.search(r"^Title:\s*(.+?)$", block, re.MULTILINE)
        abstract_match = re.search(
            r"^Abstract:\s*(.+?)(?:\nPDF:|$)", block, re.DOTALL | re.MULTILINE
        )

        if title_match and abstract_match:
            papers.append({
                "index":    int(idx_match.group(1)) if idx_match else len(papers) + 1,
                "title":    title_match.group(1).strip(),
                "abstract": abstract_match.group(1).strip().replace("\n", " "),
            })

    return papers


def call_llm(client: OpenAI, system_prompt: str, user_message: str) -> str:
    """调用 LLM，支持重试"""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_message},
                ],
                # graphrag 对 extraction 任务使用 temperature=0 以保证确定性输出
                temperature=0,
                # graphrag 默认 top_p=1
                top_p=1,
                # 锁定随机种子以提高确定性
                seed=42,
                # 强制使用 Greedy Decoding (top_k=1)，这是 Ollama/Llama.cpp 确保确定性的关键参数
                extra_body={"top_k": 1},
                # 仅用于预算控制，不作为响应长度约束（graphrag 建议）
                # 同义词映射输出可能较长，设为 4096 防止 JSON 被截断
                max_tokens=4096,
                timeout=REQUEST_TIMEOUT,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            # 指数退避 + jitter（graphrag: exponential_backoff + jitter=True）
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
                return ""


def parse_extraction_response(response: str) -> tuple[list[str], list[str], dict[str, str]]:
    """从抽取结果中解析关键词列表、关系语句列表和单篇局部的同义词词典"""
    keywords, relationships = [], []
    synonyms = {}

    # 去除 <think>...</think> 标签（deepseek-r1 可能输出内部思考链）
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

    kw_match  = re.search(r"###KEYWORDS###(.*?)(?:###RELATIONSHIPS###|$)", response, re.DOTALL)
    rel_match = re.search(r"###RELATIONSHIPS###(.*?)(?:###SYNONYMS###|$)", response, re.DOTALL)
    syn_match = re.search(r"###SYNONYMS###(.*)$", response, re.DOTALL)

    if kw_match:
        for line in kw_match.group(1).strip().splitlines():
            line = re.sub(r'^[-•*]\s*|^\d+[\.\)]\s+', '', line.strip())
            if line:
                keywords.append(line)

    if rel_match:
        for line in rel_match.group(1).strip().splitlines():
            line = re.sub(r'^[-•*]\s*|^\d+[\.\)]\s+', '', line.strip())
            if line:
                relationships.append(line)

    if syn_match:
        syn_text = syn_match.group(1).strip()
        json_match = re.search(r"\{.*\}", syn_text, re.DOTALL)
        if json_match:
            try:
                synonyms = json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

    return keywords, relationships, synonyms


def clear_model_cache():
    """清除当前模型的 KV 缓存：通过 Ollama 原生接口 keep_alive=0 卸载模型。

    说明：
      - 仅影响 MODEL_NAME 对应模型的“常驻显存/缓存”状态，不会影响 ollama list（磁盘模型列表）
      - 若 Ollama 未运行或接口不可用，只警告不终止流程
    """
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
        print(f"已清除模型 KV 缓存（已卸载显存模型）：{MODEL_NAME}")
    except Exception as e:
        print(f"警告：清除 KV 缓存失败（{e}）。将继续运行，但可能复用旧缓存。")


def load_progress() -> dict:
    """加载断点进度"""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed_indices": [], "all_keywords": {}, "all_relationships": []}


def save_progress(progress: dict):
    """保存断点进度"""
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)


def _validate_extraction(keywords: list[str], relationships: list[str], paper_title: str):
    """验证关系语句中的实体是否在关键词表中出现，记录不一致警告"""
    if not keywords or not relationships:
        return
    kw_lower = [kw.lower() for kw in keywords]
    for rel in relationships:
        rel_lower = rel.lower()
        if not any(kw in rel_lower for kw in kw_lower):
            logger.warning(
                "关系语句未引用任何已提取关键词: %r (论文: %s)",
                rel[:100], paper_title[:60],
            )


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────

def step1_extract(client: OpenAI, papers: list[dict], progress: dict):
    """Step 1：逐篇论文抽取关键词与关系"""
    completed = set(progress["completed_indices"])
    remaining = [p for p in papers if p["index"] not in completed]

    print(f"\n=== Step 1: 关系抽取 ===")
    print(f"  共 {len(papers)} 篇论文，已完成 {len(completed)} 篇，待处理 {len(remaining)} 篇\n")

    # 每次 Step 1 重新写原始关键词文件（避免与上次运行混在一起）
    open(KEYWORDS_RAW_OUT, "w", encoding="utf-8").close()

    iterator = tqdm(remaining, desc="抽取进度", unit="篇") if HAS_TQDM else remaining

    for paper in iterator:
        user_msg = f"Title: {paper['title']}\n\nAbstract: {paper['abstract']}"
        response = call_llm(client, EXTRACTION_SYSTEM_PROMPT, user_msg)
        keywords, relationships, raw_synonyms = parse_extraction_response(response)

        # 保存 LLM 原始关键词（未经任何后处理）
        with open(KEYWORDS_RAW_OUT, "a", encoding="utf-8") as f_raw:
            f_raw.write(f"Paper {paper['index']}: {paper['title']}\n")
            for kw in keywords:
                f_raw.write(f"  {kw}\n")
            f_raw.write("\n")

        # 去除关键词末尾括号，如 "A (B)" → "A"
        keywords = [re.sub(r'\s*\([^)]+\)$', '', kw).strip() for kw in keywords]

        # 篇内仅缩写 ↔ 全称（过滤后的 JSON）
        local_synonyms = _filter_local_abbr_full_synonyms(
            raw_synonyms, keywords, relationships, paper["title"], paper["abstract"]
        )
        if local_synonyms:
            sorted_syns = sorted(local_synonyms.items(), key=lambda x: len(x[0]), reverse=True)
            clean_keywords: list[str] = []
            for kw in keywords:
                clean_kw = kw
                for abbr, full in sorted_syns:
                    if abbr and isinstance(full, str) and kw.strip() == abbr.strip():
                        clean_kw = full
                        break
                if clean_kw not in clean_keywords:
                    clean_keywords.append(clean_kw)
            keywords = clean_keywords

            clean_relations: list[str] = []
            for rel in relationships:
                clean_rel = rel
                for abbr, full in sorted_syns:
                    if abbr and isinstance(full, str):
                        clean_rel = re.sub(
                            r"\b" + re.escape(abbr.strip()) + r"\b",
                            full.strip(),
                            clean_rel,
                        )
                clean_relations.append(clean_rel)
            relationships = clean_relations

        _validate_extraction(keywords, relationships, paper["title"])

        progress["all_keywords"][str(paper["index"])] = {
            "title": paper["title"],
            "keywords": keywords,
        }
        progress["all_relationships"].extend(relationships)
        progress["completed_indices"].append(paper["index"])
        save_progress(progress)

        if not HAS_TQDM:
            print(f"  [{paper['index']}/{len(papers)}] 完成: {paper['title'][:60]}...")

    # 写入 keywords.txt
    with open(KEYWORDS_OUT, "w", encoding="utf-8") as f:
        for idx_str, info in sorted(progress["all_keywords"].items(), key=lambda x: int(x[0])):
            f.write(f"Paper {idx_str}: {info['title']}\n")
            for kw in info["keywords"]:
                f.write(f"  {kw}\n")
            f.write("\n")

    total_rel = len(progress["all_relationships"])
    print(f"\nStep 1 完成：共收集 {total_rel} 条关系语句，关键词已保存至 {KEYWORDS_OUT}")


def _collect_entities(progress: dict) -> list[str]:
    """从 Step 1 提取的关键词中收集所有去重实体名"""
    entity_set = set()
    for info in progress["all_keywords"].values():
        for kw in info["keywords"]:
            kw = kw.strip()
            if kw:
                entity_set.add(kw)
    return sorted(entity_set)


def _call_synonym_llm(client: OpenAI, entities: list[str], batch_no: int, total: int) -> dict[str, str]:
    """调用一次 LLM 获取实体列表的同义词映射，返回 {变体 -> 规范名} 字典"""
    user_msg = "Entity list:\n" + "\n".join(entities)
    response = call_llm(client, SYNONYM_MAP_SYSTEM_PROMPT, user_msg)
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

    json_match = re.search(r"\{.*\}", response, re.DOTALL)
    if not json_match:
        msg = f"第 {batch_no}/{total} 批：模型输出中未找到 JSON 对象，可能被截断或格式错误，跳过本批"
        print(f"  [警告] {msg}")
        logger.warning("%s\n--- 模型原始输出 ---\n%s\n---", msg, response[:500])
        return {}
    try:
        raw: dict = json.loads(json_match.group())
        parsed = {
            v.strip(): c.strip()
            for v, c in raw.items()
            if isinstance(v, str) and isinstance(c, str)
            and v.strip().lower() != c.strip().lower()
        }
        return _govern_synonym_map(parsed, batch_no, total)
    except json.JSONDecodeError as exc:
        msg = f"第 {batch_no}/{total} 批：JSON 解析失败（{exc}），可能输出被截断，跳过本批"
        print(f"  [警告] {msg}")
        logger.warning("%s\n--- 提取到的 JSON 片段 ---\n%s\n---", msg, json_match.group()[:500])
        return {}


def _is_acronym_of(abbr: str, full: str) -> bool:
    """判断 abbr 是否是 full 的合理缩写（大小写不敏感）。

    采用两种匹配策略，任一命中即返回 True：
      1. 首字母子序列匹配：abbr 的每个字母依次匹配 full 各单词的首字母子集
         （允许跳过单词，适应 MoE/FFN/CNN 等忽略介词/停用词的缩写）
         例：FFN → Feed-Forward Network ✓（F,F,N 依次匹配各词首字母）
             MoE → Mixture-of-Experts ✓（M,E 匹配，忽略 "of"）
             NeRF → Neural Radiance Field ✓（N,R,F 匹配，e 被跳过）
      2. 字符子序列匹配（宽松兜底）：abbr 的每个字母按顺序出现在 full 的字符中
         （适应 ViT → Vision Transformer 此类取前几字母的缩写）
         但需满足：abbr 长度 ≤ full 中单词数 * 3，防止误命中普通长词

    主动排除的非缩写情形：
      - abbr 含数字、连字符、空格（如 cMamba、iMamba 含前缀字母，不属于缩写）
      - abbr 与 full 长度差极小（|len(abbr) - len(full)| ≤ 2），属于拼写变体
    """
    abbr = abbr.strip()
    full = full.strip()
    # 只对纯字母缩写做判断，含连字符/空格/数字的不视为缩写
    if not re.fullmatch(r'[A-Za-z]+', abbr):
        return False
    # 拼写变体（长度差很小）不是缩写
    if abs(len(abbr) - len(full)) <= 2:
        return False
    # 缩写通常远短于全名（比例保护）
    if len(abbr) > len(full) * 0.6:
        return False

    abbr_upper = abbr.upper()
    tokens = re.split(r'[\s\-]+', full)
    tokens = [t for t in tokens if t]
    initials = [t[0].upper() for t in tokens]

    # 策略1：abbr 各字符作为 initials 的子序列匹配
    ai = 0
    ii = 0
    while ai < len(abbr_upper) and ii < len(initials):
        if initials[ii] == abbr_upper[ai]:
            ai += 1
        ii += 1
    if ai == len(abbr_upper):
        return True

    # 策略2：字符子序列匹配（宽松兜底，需缩写长度 ≤ token数*3）
    if len(abbr) <= len(tokens) * 3:
        full_upper = full.upper()
        pos = 0
        for ch in abbr_upper:
            idx = full_upper.find(ch, pos)
            if idx == -1:
                return False
            pos = idx + 1
        return True

    return False


def _is_abbreviation_fullname_pair(a: str, b: str) -> bool:
    """若两词构成缩写↔全称（任一侧满足 _is_acronym_of）则返回 True，用于全局阶段拦截。"""
    a, b = a.strip(), b.strip()
    if not a or not b:
        return False
    return _is_acronym_of(a, b) or _is_acronym_of(b, a)


def _normalize_abbr_to_full(variant: str, canonical: str) -> tuple[str, str] | None:
    """将模型给出的一对词归一为 (缩写, 全称)；若不构成缩写↔全称则返回 None。"""
    v, c = variant.strip(), canonical.strip()
    if not v or not c:
        return None
    if _is_acronym_of(v, c):
        return v, c
    if _is_acronym_of(c, v):
        return c, v
    return None


def _filter_local_abbr_full_synonyms(
    raw: dict,
    keywords: list[str],
    relationships: list[str],
    title: str,
    abstract: str,
) -> dict[str, str]:
    """只保留本篇标题/摘要/关键词/关系句上下文中可验证的缩写→全称映射。"""
    out: dict[str, str] = {}
    if not raw or not isinstance(raw, dict):
        return out
    ctx = " ".join([title, abstract, " ".join(keywords), " ".join(relationships)]).lower()
    for variant, canonical in raw.items():
        if not isinstance(variant, str) or not isinstance(canonical, str):
            continue
        pair = _normalize_abbr_to_full(variant, canonical)
        if pair is None:
            logger.debug("篇内同义词已丢弃（非缩写↔全称）: %r -> %r", variant, canonical)
            continue
        abbr, full = pair
        if abbr.lower() not in ctx or full.lower() not in ctx:
            logger.debug("篇内同义词已丢弃（未在上下文中同时出现）: %r -> %r", abbr, full)
            continue
        if abbr in out and out[abbr].lower() != full.lower():
            logger.warning(
                "篇内同义词冲突，保留最后一次映射: %r -> %r（曾 -> %r）",
                abbr, full, out[abbr],
            )
        out[abbr] = full
    return out


def _govern_synonym_map(raw_map: dict[str, str], batch_no: int, total: int) -> dict[str, str]:
    """对 LLM 产出的同义词映射做规则校正，避免领域误合并。

    规范化步骤（对所有映射统一执行，优先于过滤）：
      N1. 去除 canonical 尾部括号缩写 "Full Name (ABBR)" → "Full Name"
          目的：使规范名与 _pre_normalize_rels 处理后的关系语句一致，
          避免同一实体在图谱中出现「有括号」和「无括号」两个独立节点。

    拒绝策略（按优先级排列）：
      X1. canonical（规范化后）含逗号 → 描述性短语，不是合法实体名
      X2. 构成缩写↔全称对（任一侧）→ 全局阶段禁止，仅篇内处理
      X3. canonical 比 variant 短超过 2 字符 → 方向错误（全名→缩写）
      X4. 在 BLOCKED_SYNONYM_PAIRS 中
    """
    governed: dict[str, str] = {}

    for variant, canonical in raw_map.items():
        v_key = variant.strip().lower()
        c_key = canonical.strip().lower()

        # 0) 应用强制规范名（FORCED_CANONICAL 最高优先级，先于一切过滤）
        if v_key in FORCED_CANONICAL:
            canonical = FORCED_CANONICAL[v_key]
            c_key = canonical.lower()
        elif c_key in FORCED_CANONICAL:
            canonical = FORCED_CANONICAL[c_key]
            c_key = canonical.lower()

        # N1) 规范化：去除 canonical 尾部括号缩写后缀（任意长度）
        #     "Feed-Forward Network (FFN)"  → "Feed-Forward Network"
        #     "Mixture-of-Experts (MoE)"    → "Mixture-of-Experts"
        #     不含括号的名称（如 "IP-Adapter"）保持不变
        canonical = re.sub(r'\s*\([^)]*\)\s*$', '', canonical).strip()
        c_key = canonical.lower()

        # canonical_plain 此时已无括号，直接用于后续缩写判断
        canonical_plain = canonical

        # X1) 通用拦截：canonical 含逗号 → 描述性短语，不是合法实体名
        if ',' in canonical:
            logger.warning(
                "第 %d/%d 批：拦截描述性短语映射（canonical 含逗号）%r -> %r",
                batch_no, total, variant, canonical,
            )
            continue

        # X2) 全局阶段禁止缩写↔全称（篇内 Step 1 已处理；此处仅保留跨篇语义别名）
        if _is_abbreviation_fullname_pair(variant, canonical_plain):
            logger.warning(
                "第 %d/%d 批：拦截缩写↔全称映射（全局仅语义别名）%r -> %r",
                batch_no, total, variant, canonical,
            )
            continue

        # X3) 通用拦截：canonical 比 variant 短超过 2 字符的映射
        # 说明模型把「全名」映射到「缩写」，方向反了
        if len(canonical) < len(variant) - 2:
            logger.warning(
                "第 %d/%d 批：拦截反向映射（全名到缩写）%r -> %r",
                batch_no, total, variant, canonical,
            )
            continue

        # X4) 屏蔽明确的人工黑名单错误映射
        if (v_key, c_key) in BLOCKED_SYNONYM_PAIRS:
            logger.warning(
                "第 %d/%d 批：拦截黑名单错误映射 %r -> %r",
                batch_no, total, variant, canonical,
            )
            continue

        # 自映射检查（经 FORCED_CANONICAL 及规范化修正后重新检查）
        if v_key == c_key:
            continue

        governed[variant] = canonical

    return governed


def _resolve_transitive(raw_map: dict[str, str]) -> dict[str, str]:
    """追踪传递链：若 A→B 且 B→C，则统一为 A→C、B→C"""
    resolved = {}
    for variant, canonical in raw_map.items():
        # 沿链追踪到最终规范名（最多追踪 10 跳，防死循环）
        final = canonical
        for _ in range(10):
            if final in raw_map and raw_map[final].lower() != final.lower():
                final = raw_map[final]
            else:
                break
        if variant.lower() != final.lower():
            resolved[variant] = final
    return resolved


def _build_synonym_map(client: OpenAI, entities: list[str]) -> dict[str, str]:
    """多轮迭代建立全局同义词映射表。

    前 SYNONYM_PASSES-1 轮：分批输入，每轮用上轮规范名作为下轮输入，逐轮压缩实体数量
    最后一轮：把当前所有规范名一次性全部发送，彻底消解跨批次残余同义词
    最终对所有轮结果做传递链追踪，输出全局唯一映射表
    """
    current_entities = entities
    accumulated_map: dict[str, str] = {}

    for pass_no in range(1, SYNONYM_PASSES + 1):
        is_final = (pass_no == SYNONYM_PASSES)

        if is_final:
            # 最后一轮：全部一次性发送，不分批，确保 LLM 同时看到所有规范名
            print(f"\n  【第 {pass_no} 轮——最终轮】共 {len(current_entities)} 个规范名，一次性全部发送")
            pass_map = _call_synonym_llm(client, current_entities, 1, 1)
            print(f"  最终轮完成，发现跨批次映射: {len(pass_map)} 条")
        else:
            # 前 N-1 轮：分批输入
            batches = [current_entities[i:i + ENTITY_BATCH_SIZE]
                       for i in range(0, len(current_entities), ENTITY_BATCH_SIZE)]
            print(f"\n  【第 {pass_no} 轮】共 {len(current_entities)} 个实体，分 {len(batches)} 批")
            pass_map: dict[str, str] = {}
            iterator = tqdm(enumerate(batches, 1), total=len(batches),
                            desc=f"第{pass_no}轮", unit="批") if HAS_TQDM else enumerate(batches, 1)
            for batch_no, batch in iterator:
                batch_result = _call_synonym_llm(client, batch, batch_no, len(batches))
                pass_map.update(batch_result)
                if not HAS_TQDM:
                    print(f"  第 {pass_no} 轮批次 {batch_no}/{len(batches)} 完成，"
                          f"当前轮映射条目数: {len(pass_map)}")

        # 将本轮结果合并到 accumulated_map：更新已有条目的规范名
        for variant in list(accumulated_map):
            accumulated_map[variant] = pass_map.get(accumulated_map[variant], accumulated_map[variant])
        # 加入本轮新发现的映射
        for variant, canonical in pass_map.items():
            if variant.lower() != canonical.lower():
                accumulated_map.setdefault(variant, canonical)

        if is_final:
            break

        # 准备下一轮输入：本轮规范名去重，数量会持续压缩
        new_canonicals = sorted(set(pass_map.values()))
        print(f"  第 {pass_no} 轮完成，实体数从 {len(current_entities)} 压缩至 {len(new_canonicals)}")

        if len(new_canonicals) == 0 or len(new_canonicals) >= len(current_entities):
            # 无法进一步压缩，提前进入最终轮
            print(f"  实体数无法进一步压缩，提前进入最终轮")
            current_entities = sorted(set(accumulated_map.values()))
            print(f"\n  【最终轮（提前）】共 {len(current_entities)} 个规范名，一次性全部发送")
            final_map = _call_synonym_llm(client, current_entities, 1, 1)
            for variant in list(accumulated_map):
                accumulated_map[variant] = final_map.get(accumulated_map[variant], accumulated_map[variant])
            for variant, canonical in final_map.items():
                if variant.lower() != canonical.lower():
                    accumulated_map.setdefault(variant, canonical)
            break

        current_entities = new_canonicals

    # 传递链追踪：处理 A→B→C 残留
    final_map = _resolve_transitive(accumulated_map)
    print(f"\n  全部 {SYNONYM_PASSES} 轮迭代完成：共 {len(final_map)} 条全局同义词映射")
    return final_map


# 预编译：自我重复括号  "X (X)" → "X"（LLM 将缩写展开为与前文相同的全名后嵌入括号）
_SELF_DUP_PAREN = re.compile(r'([\w][\w\s\-/:.]+?)\s+\(\1\)', re.IGNORECASE)
# 预编译：嵌套冗余括号  "X (X (Y))" → "X (Y)"
_NESTED_PAREN = re.compile(r'([\w][\w\s\-/:.]+?) \(\1 \(([^)]+)\)\)')
# 预编译：行内短括号注释  "Name (ABBR ≤30字符)" → "Name"（不含句点，避免误删从句）
_INLINE_PAREN = re.compile(r'\s+\([^).\n]{1,30}\)')


def _pre_normalize_rels(relationships: list[str]) -> list[str]:
    """在同义词替换前，清理关系语句中实体名里的括号注释。

    提取模型常将实体写成 "全名 (缩写)" 或 "全名 (全名 (缩写))" 格式，
    但关键词表只有干净的名称；此步骤先消除括号，使实体名与映射表对齐。

    处理规则：
      1. 嵌套冗余：X (X (Y))       → X (Y)   （反复应用直至稳定）
      2. 行内注释：Name (ABBR/短语) → Name    （括号内容 ≤ 30 字符且不含句点）
    """
    result = []
    for line in relationships:
        # 规则 0：去除自我重复 "X (X)" 模式（LLM 将缩写展开为全名填入括号）
        prev = None
        while prev != line:
            prev = line
            line = _SELF_DUP_PAREN.sub(r'\1', line)
        # 规则 1：反复去除 "外层文本 (同样文本 (内层))" 冗余，直到无变化
        prev = None
        while prev != line:
            prev = line
            line = _NESTED_PAREN.sub(r'\1 (\2)', line)
        # 规则 2：去除剩余的短括号注释
        line = _INLINE_PAREN.sub('', line)
        result.append(line)
    return result


def _build_synonym_replacement_patterns(
    synonym_map: dict[str, str],
) -> list[tuple[re.Pattern, str]]:
    """按变体长度降序预编译边界敏感替换模式，避免短串先匹配挡掉长串。"""
    sorted_variants = sorted(synonym_map.keys(), key=len, reverse=True)
    return [
        (
            re.compile(
                r"(?<![a-zA-Z0-9])" + re.escape(v) + r"(?![a-zA-Z0-9])",
                re.IGNORECASE,
            ),
            synonym_map[v],
        )
        for v in sorted_variants
    ]


def _apply_synonym_patterns(text: str, patterns: list[tuple[re.Pattern, str]]) -> str:
    for pattern, canonical in patterns:
        text = pattern.sub(canonical, text)
    return text


def _apply_synonym_map(relationships: list[str], synonym_map: dict[str, str]) -> list[str]:
    """阶段二：用映射表对所有关系语句做字符串替换（纯 Python，无 LLM 调用）"""
    if not synonym_map:
        return relationships
    patterns = _build_synonym_replacement_patterns(synonym_map)
    return [_apply_synonym_patterns(rel, patterns) for rel in relationships]


def step2_synonym_replace(client: OpenAI, progress: dict):
    """Step 2：两阶段全局语义同义词消解（不含缩写↔全称）
    阶段一：从 Step 1 关键词中提取所有实体，分批调用 LLM 建立全局映射表
    阶段二：用映射表对关系语句与关键词做纯 Python 边界替换；关键词按规范名去重写回文件与 progress
    """
    all_rels = progress["all_relationships"]
    if not all_rels:
        print("\nStep 2: 无关系语句可处理，跳过")
        return

    print(f"\n=== Step 2: 全局同义词消解 ===")
    print(f"  共 {len(all_rels)} 条关系语句\n")

    # 阶段一：全局建映射表
    entities = _collect_entities(progress)
    synonym_map = _build_synonym_map(client, entities)
    print(f"\n  映射表建立完成：共 {len(synonym_map)} 条同义词映射")

    # 保存映射表供人工核查
    with open(SYNONYM_MAP_OUT, "w", encoding="utf-8") as f:
        json.dump(synonym_map, f, ensure_ascii=False, indent=2)
    print(f"  映射表已保存至 {SYNONYM_MAP_OUT}")

    # 预规范化：先去除实体名中的括号注释，使实体名与映射表 key 对齐
    print(f"\n  预规范化：清理关系语句中实体名的括号注释...")
    normalized = _pre_normalize_rels(all_rels)
    removed = sum(1 for a, b in zip(all_rels, normalized) if a != b)
    print(f"  清理完成：{removed} 条语句被规范化")

    # 阶段二：纯 Python 替换，无需再调用 LLM
    print(f"\n  正在对 {len(normalized)} 条语句应用映射表...")
    patterns = _build_synonym_replacement_patterns(synonym_map)
    standardized = [_apply_synonym_patterns(rel, patterns) for rel in normalized]

    # 写入 relationships.txt
    with open(RELATIONS_OUT, "w", encoding="utf-8") as f:
        for line in standardized:
            f.write(line + "\n")

    print(f"  Step 2 完成：{len(standardized)} 条标准化关系语句已保存至 {RELATIONS_OUT}")

    # 用同一全局映射对齐各篇关键词（去重），与关系句实体一致
    if synonym_map:
        print(f"\n  正在对关键词列表应用全局映射表...")
        for info in progress["all_keywords"].values():
            new_kws: list[str] = []
            seen_l: set[str] = set()
            for kw in info["keywords"]:
                nk = _apply_synonym_patterns(kw, patterns).strip()
                if not nk:
                    continue
                key = nk.lower()
                if key in seen_l:
                    continue
                seen_l.add(key)
                new_kws.append(nk)
            info["keywords"] = new_kws
        save_progress(progress)
        with open(KEYWORDS_OUT, "w", encoding="utf-8") as f:
            for idx_str, info in sorted(progress["all_keywords"].items(), key=lambda x: int(x[0])):
                f.write(f"Paper {idx_str}: {info['title']}\n")
                for kw in info["keywords"]:
                    f.write(f"  {kw}\n")
                f.write("\n")
        print(f"  关键词已按全局映射更新并保存至 {KEYWORDS_OUT}")


def main():
    base_dir = Path(__file__).parent
    os.chdir(base_dir)

    run_dir = allocate_next_run_output_dir(base_dir)
    configure_run_outputs(run_dir)
    print(f"本次运行输出目录：{run_dir}")

    # 清除 KV 缓存，避免旧缓存污染本次结果
    clear_model_cache()

    # 检查输入文件
    if not os.path.exists(PAPERS_FILE):
        print(f"错误：找不到输入文件 {PAPERS_FILE}")
        sys.exit(1)

    print(f"正在解析论文文件：{PAPERS_FILE}")
    papers = parse_papers(PAPERS_FILE)
    print(f"解析完成：共 {len(papers)} 篇论文")

    # 初始化 Ollama 客户端
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)

    # 加载断点进度
    progress = load_progress()

    # Step 1: 关系抽取
    step1_extract(client, papers, progress)

    # Step 2: 同义词替换
    step2_synonym_replace(client, progress)

    print("\n全部完成！")
    print(f"  关键词文件：{KEYWORDS_OUT}")
    print(f"  关系文件：  {RELATIONS_OUT}")


if __name__ == "__main__":
    main()