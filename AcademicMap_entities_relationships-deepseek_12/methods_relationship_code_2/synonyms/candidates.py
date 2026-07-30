"""Build and route embedding-similarity candidates deterministically."""

from __future__ import annotations

import logging
import math


logger = logging.getLogger("synonym_detector")


def build_similarity_pairs(
    embeddings: dict[str, list[float]],
    auto_same_threshold: float,
    llm_threshold: float,
    query_terms: set[str] | None = None,
) -> list[dict]:
    """计算所有实体对的余弦相似度，并按阈值分流。

    Args:
        embeddings:          {实体名: 向量}。
        auto_same_threshold: 超过该值直接进入 auto_same 路由（如 0.92）。
        llm_threshold:       超过该值进入 llm 路由（如 0.85），低于则 drop。

    Returns:
        
        {
            "term_a": str,
            "term_b": str,
            "score":  float,
            "route":  "auto_same" | "llm" | "drop",
        }
    """
    if llm_threshold < 0 or auto_same_threshold > 1:
        raise ValueError("阈值范围非法：要求 0 <= llm_threshold 且 auto_same_threshold <= 1")
    if auto_same_threshold < llm_threshold:
        raise ValueError("阈值配置非法：auto_same_threshold 必须 >= llm_threshold")

    terms = list(embeddings.keys())
    queries = {str(value) for value in query_terms} if query_terms is not None else None
    if len(terms) < 2:
        return []

    # 预计算每个向量的 L2 范数，减少重复计算
    norms: dict[str, float] = {}
    for term in terms:
        vec = embeddings[term]
        if not vec:
            raise ValueError(f"实体 {term!r} 的向量为空")
        norm = math.sqrt(sum(float(x) * float(x) for x in vec))
        if norm == 0:
            raise ValueError(f"实体 {term!r} 的向量范数为 0，无法计算余弦相似度")
        norms[term] = norm

    pairs: list[dict] = []
    drop_count = 0
    auto_same_count = 0
    llm_count = 0

    for i in range(len(terms)):
        term_a = terms[i]
        vec_a = embeddings[term_a]
        for j in range(i + 1, len(terms)):
            term_b = terms[j]
            if queries is not None and term_a not in queries and term_b not in queries:
                continue
            vec_b = embeddings[term_b]
            if len(vec_a) != len(vec_b):
                raise ValueError(
                    f"向量维度不一致：{term_a!r}={len(vec_a)} 维, {term_b!r}={len(vec_b)} 维"
                )

            dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
            score = dot / (norms[term_a] * norms[term_b])

            # 浮点数保护：把极小越界裁剪到 [-1, 1]
            if score > 1:
                score = 1.0
            elif score < -1:
                score = -1.0

            if score > auto_same_threshold:
                route = "auto_same"
                auto_same_count += 1
            elif score >= llm_threshold:
                route = "llm"
                llm_count += 1
            else:
                route = "drop"
                drop_count += 1

            pairs.append(
                {
                    "term_a": term_a,
                    "term_b": term_b,
                    "score": score,
                    "route": route,
                }
            )

    logger.info(
        "相似度计算完成：实体=%d，pair=%d，auto_same=%d，llm=%d，drop=%d，阈值(auto=%.2f,llm=%.2f)",
        len(terms),
        len(pairs),
        auto_same_count,
        llm_count,
        drop_count,
        auto_same_threshold,
        llm_threshold,
    )
    return pairs


def build_auto_same_results(pairs: list[dict]) -> list[dict]:
    """把 route="auto_same" 的候选对直接标记为 SAME，产出统一格式的结果记录。

    Args:
        pairs: 经 build_similarity_pairs 产出的候选对（只处理 auto_same 路由）。

    Returns:
        结果记录列表，每条格式：
        {
            "term_a": str,
            "term_b": str,
            "score":  float,
            "label":  "SAME",
            "via":    "auto_same",
        }
    """
    results: list[dict] = []
    skipped = 0

    for pair in pairs:
        route = pair.get("route")
        if route != "auto_same":
            skipped += 1
            continue

        term_a = pair.get("term_a")
        term_b = pair.get("term_b")
        score = pair.get("score")

        if not isinstance(term_a, str) or not term_a.strip():
            raise ValueError(f"auto_same pair 缺少合法 term_a: {pair!r}")
        if not isinstance(term_b, str) or not term_b.strip():
            raise ValueError(f"auto_same pair 缺少合法 term_b: {pair!r}")
        if not isinstance(score, (int, float)):
            raise ValueError(f"auto_same pair 缺少合法 score: {pair!r}")

        results.append(
            {
                "term_a": term_a,
                "term_b": term_b,
                "score": float(score),
                "label": "SAME",
                "via": "auto_same",
            }
        )

    logger.info(
        "auto_same 直判完成：输入=%d，输出=%d，跳过(非auto_same)=%d",
        len(pairs),
        len(results),
        skipped,
    )
    return results
