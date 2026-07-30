"""Choose canonical entity names and build the final synonym map."""

from __future__ import annotations

import logging


logger = logging.getLogger("synonym_detector")


def _canonical_sort_key(name: str) -> tuple:
    """生成 canonical 选择的排序键，值越大越优先。

    策略（依次比较）：
        1. 更长的名称优先（全称优于缩写）
        2. 混合大小写优先于全大写/全小写（如 NeRF > NERF > nerf）
        3. 字母序作为兜底（保证稳定性）
    """
    is_mixed = not name.isupper() and not name.islower() and any(c.isalpha() for c in name)
    return (len(name), is_mixed, name)


def choose_canonical_name(group: list[str]) -> str:
    """从一个同义词连通簇中选出 canonical 名称。

    Args:
        group: 同一簇中所有实体名（含变体）。

    Returns:
        选中的 canonical 字符串。
    """
    if not group:
        raise ValueError("空同义词簇，无法选择 canonical")
    if len(group) == 1:
        return group[0]
    return max(group, key=_canonical_sort_key)


def build_synonym_map_from_groups(groups: list[list[str]]) -> dict[str, str]:
    """把同义词连通簇列表转成 {variant: canonical} 映射表。

    Args:
        groups: 每个子列表为一组同义词（e.g. ["BatchNorm", "Batch Normalization"]）。

    Returns:
        {variant: canonical} 字典（不含 canonical 自身）。
    """
    synonym_map: dict[str, str] = {}
    for group in groups:
        canonical = choose_canonical_name(group)
        for name in group:
            if name != canonical:
                synonym_map[name] = canonical

    logger.info(
        "synonym_map 构建完成：%d 个簇 → %d 条映射",
        len(groups), len(synonym_map),
    )
    return synonym_map
