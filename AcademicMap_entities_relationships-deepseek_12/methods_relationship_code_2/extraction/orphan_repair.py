"""Parse the model decisions used by orphan entity and endpoint repair."""

from __future__ import annotations

import re

from ..shared.request_metrics import clean_reasoning_output


def _parse_entity_type_choice(raw_output: str, candidates: list[str]) -> str | None:
    """从 LLM 输出中解析候选类型之一（verbatim）。失败返回 None。"""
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


def _parse_orphan_diagnose_response(
    raw_output: str,
    keywords: list[str],
    valid_types: list[str],
) -> tuple[str, str | None] | None:
    """解析关系端点 ABC 诊断的 LLM 输出。

    返回 ``("ALIAS", canonical_keyword)`` / ``("ADD", entity_type)`` / ``("DROP", None)``；
    解析失败返回 ``None``（调用方据此重试）。
    """
    cleaned = clean_reasoning_output(raw_output)
    action_matches = list(re.finditer(r"ACTION:\s*(ALIAS|ADD|DROP)\b", cleaned, re.IGNORECASE))
    m = action_matches[-1] if action_matches else None
    if not m:
        return None
    action = m.group(1).upper()
    segment = cleaned[m.start():]

    if action == "DROP":
        return ("DROP", None)

    if action == "ALIAS":
        can_m = re.search(
            r"CANONICAL:\s*(.+?)(?:\||\n|$)", segment, re.IGNORECASE | re.MULTILINE,
        )
        if not can_m:
            return None
        canonical = can_m.group(1).strip().strip('"\'').strip("`*").strip()
        if not canonical:
            return None
        if canonical in keywords:
            return ("ALIAS", canonical)
        lower_map = {k.lower(): k for k in keywords}
        if canonical.lower() in lower_map:
            return ("ALIAS", lower_map[canonical.lower()])
        return None

    if action == "ADD":
        type_m = re.search(
            r"TYPE:\s*(.+?)(?:\||\n|$)", segment, re.IGNORECASE | re.MULTILINE,
        )
        if not type_m:
            return None
        etype = type_m.group(1).strip().strip('"\'').strip("`*").strip()
        if etype in valid_types:
            return ("ADD", etype)
        for vt in valid_types:
            if etype.lower() == vt.lower():
                return ("ADD", vt)
        return None

    return None
