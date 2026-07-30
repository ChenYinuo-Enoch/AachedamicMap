"""Deterministic surface normalization and synonym replacement."""

from __future__ import annotations

import re
import unicodedata


_SURFACE_HYPHENS = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
})
_SELF_DUP_PAREN = re.compile(r'([\w][\w\s\-/:.]+?)\s+\(\1\)', re.IGNORECASE)
_NESTED_PAREN = re.compile(r'([\w][\w\s\-/:.]+?) \(\1 \(([^)]+)\)\)')
_INLINE_PAREN = re.compile(r'\s+\([^).\n]{1,30}\)')


def _resolve_transitive(raw_map: dict[str, str]) -> dict[str, str]:
    """追踪传递链：若 A→B 且 B→C，则统一为 A→C、B→C"""
    resolved = {}
    for variant, canonical in raw_map.items():
        final = canonical
        for _ in range(10):
            if final in raw_map and raw_map[final] != final:
                final = raw_map[final]
            else:
                break
        if variant != final:
            resolved[variant] = final
    return resolved


def _surface_key(name: str) -> str:
    """Key for obvious spelling/case/spacing variants only."""
    text = unicodedata.normalize("NFKC", str(name or "")).translate(_SURFACE_HYPHENS)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*([/:])\s*", r"\1", text)
    text = re.sub(r"[\s_-]+", " ", text)
    return text.casefold()


def _surface_canonical_score(name: str) -> tuple[int, int, str]:
    stripped = str(name or "").strip()
    letters = [ch for ch in stripped if ch.isalpha()]
    is_short_acronym = bool(letters) and len(letters) <= 10 and all(ch.isupper() for ch in letters)
    has_title_shape = any(word[:1].isupper() for word in re.split(r"[\s_/-]+", stripped) if word)
    has_mixed_case = any(ch.isupper() for ch in stripped) and any(ch.islower() for ch in stripped)
    score = (3 if is_short_acronym else 0) + (2 if has_title_shape else 0) + (1 if has_mixed_case else 0)
    return score, -len(stripped), stripped


def _build_surface_synonym_map(entities: list[str]) -> dict[str, str]:
    groups: dict[str, list[str]] = {}
    for entity in entities:
        key = _surface_key(entity)
        if key:
            groups.setdefault(key, []).append(entity)

    mapping: dict[str, str] = {}
    for variants in groups.values():
        unique = sorted(set(v.strip() for v in variants if v and v.strip()))
        if len(unique) < 2:
            continue
        canonical = max(unique, key=_surface_canonical_score)
        for variant in unique:
            if variant != canonical:
                mapping[variant] = canonical
    return mapping


def _pre_normalize_rels(relationships: list[str]) -> list[str]:
    """在同义词替换前，清理关系语句中实体名里的括号注释。"""
    result = []
    for line in relationships:
        prev = None
        while prev != line:
            prev = line
            line = _SELF_DUP_PAREN.sub(r'\1', line)
        prev = None
        while prev != line:
            prev = line
            line = _NESTED_PAREN.sub(r'\1 (\2)', line)
        line = _INLINE_PAREN.sub('', line)
        result.append(line)
    return result


def _apply_synonym_map_string(text: str, synonym_map: dict[str, str]) -> str:

    """对单行文本按 synonym_map 做单 pass、边界感知、大小写不敏感替换。

    所有匹配都基于原始 text 完成，替换后的 canonical 不会在同一轮里继续触发其它
    synonym 规则，避免 ``3D Gaussian Splatting`` → ``4D 4D Gaussian Splatting``。
    """
    if not synonym_map:
        return text

    canonical_by_lower = {
        variant.lower(): canonical
        for variant, canonical in synonym_map.items()
        if variant and canonical
    }
    if not canonical_by_lower:
        return text

    variants = sorted(canonical_by_lower.keys(), key=len, reverse=True)
    alternation = "|".join(re.escape(v) for v in variants)
    pattern = re.compile(
        r"(?<![a-zA-Z0-9])(" + alternation + r")(?![a-zA-Z0-9])",
        re.IGNORECASE,
    )

    def repl(match: re.Match[str]) -> str:
        return canonical_by_lower[match.group(1).lower()]

    return pattern.sub(repl, text)


def _apply_synonym_map(relationships: list[str], synonym_map: dict[str, str]) -> list[str]:
    """用映射表对所有关系语句做字符串替换（纯 Python，无 LLM 调用）"""
    return [_apply_synonym_map_string(rel, synonym_map) for rel in relationships]
