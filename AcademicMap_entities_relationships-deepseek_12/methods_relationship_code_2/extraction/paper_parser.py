"""Parse the legacy Paper N text format and derive stable run slots."""

from __future__ import annotations

import re


def progress_slot_key(paper: dict) -> int:
    """progress.json / completed_indices 使用的内部序号（与文件内 ``Paper N`` 编号脱钩）。

    优先级：``run_index``（main.py 写入 ``new/i`` 时注入）→ ``run_slot``（兼容旧字段）
    → ``source_order``（解析顺序，重复 Paper 编号仍唯一）→ ``index``（文件内编号）。
    """
    if "run_index" in paper:
        return int(paper["run_index"])
    if "run_slot" in paper:
        return int(paper["run_slot"])
    if "source_order" in paper:
        return int(paper["source_order"])
    return int(paper["index"])


def _completed_tokens(progress: dict) -> set[str]:
    """与 ``completed_indices`` 比对用（兼容 JSON 中 int/str 混存）。"""
    out: set[str] = set()
    for x in progress.get("completed_indices") or []:
        if isinstance(x, int):
            out.add(str(x))
        elif isinstance(x, str) and x.strip().isdigit():
            out.add(str(int(x.strip())))
        else:
            out.add(str(x))
    return out


def _keywords_raw_header_line(paper: dict) -> str:
    """keywords_raw 区块首行：槽位与文件内编号不同时标出来源。"""
    slot = progress_slot_key(paper)
    src = paper.get("index")
    title = paper["title"]
    if src is not None and int(src) != int(slot):
        return f"slot {slot} (source Paper {src}): {title}\n"
    return f"Paper {src}: {title}\n"


def parse_papers(filepath: str) -> list[dict]:
    """将论文文件解析为列表；每项含 ``index``（文件内编号）、``source_order``（解析顺序 1..n）。"""
    separator = "=" * 80
    papers = []
    source_order = 0
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    blocks = content.split(separator)
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        idx_match = re.search(r"^Paper\s+(\d+)", block, re.MULTILINE)
        title_match = re.search(r"^Title:\s*(.+?)$", block, re.MULTILINE)
        abstract_match = re.search(
            r"^Abstract:\s*(.+?)(?:\nPDF:|$)", block, re.DOTALL | re.MULTILINE
        )

        if title_match and abstract_match:
            source_order += 1
            papers.append({
                "index": int(idx_match.group(1)) if idx_match else len(papers) + 1,
                "source_order": source_order,
                "title": title_match.group(1).strip(),
                "abstract": abstract_match.group(1).strip().replace("\n", " "),
            })

    return papers
