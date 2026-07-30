from __future__ import annotations

import re
from dataclasses import dataclass

_STOPWORDS = {"a", "an", "and", "for", "in", "of", "on", "the", "to", "with"}
_HEAD_SYNONYMS = {
    "architectures": "architecture",
    "classifiers": "classifier",
    "frameworks": "framework",
    "graphs": "graph",
    "layers": "layer",
    "methods": "method",
    "models": "model",
    "networks": "network",
    "systems": "system",
}
_VERSION = re.compile(r"(?i)(?<![a-z0-9])(?:v(?:ersion)?\s*)?\d+(?:\.\d+)*|\b[234]d\b")


def normalized_tokens(value: str) -> tuple[str, ...]:
    tokens = [token.casefold() for token in re.findall(r"[A-Za-z0-9]+", value)]
    return tuple(_HEAD_SYNONYMS.get(token, token) for token in tokens if token not in _STOPWORDS)


def head_term(value: str) -> str:
    tokens = normalized_tokens(value)
    return tokens[-1] if tokens else ""


def _acronym(value: str) -> str:
    return "".join(token[0] for token in normalized_tokens(value) if token).upper()


def _parenthesized_expansion(left: str, right: str) -> bool:
    for short, long in ((left, right), (right, left)):
        compact = re.sub(r"[^A-Za-z0-9]", "", short).upper()
        if 2 <= len(compact) <= 12 and compact == _acronym(long):
            return True
    return False


def head_term_compatible(left: str, right: str) -> bool:
    left_head, right_head = head_term(left), head_term(right)
    return bool(left_head and right_head and left_head == right_head) or _parenthesized_expansion(left, right)


def second_pass_contradiction(left: str, right: str) -> str:
    left_versions = tuple(token.casefold() for token in _VERSION.findall(left))
    right_versions = tuple(token.casefold() for token in _VERSION.findall(right))
    if left_versions != right_versions and (left_versions or right_versions):
        return "version_or_dimension_conflict"
    if not head_term_compatible(left, right):
        return "head_term_conflict"
    return ""


def deterministic_same_hint(left: str, right: str) -> bool:
    left_tokens, right_tokens = normalized_tokens(left), normalized_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    if left_tokens == right_tokens:
        return True
    if _parenthesized_expansion(left, right):
        return True
    return False


@dataclass(frozen=True)
class GoldMetrics:
    pair_count: int
    predicted_same_count: int
    true_positive_count: int
    false_merge_count: int
    precision: float
    same_recall: float
    confusion_matrix: dict[str, int]
    category_confusion: dict[str, dict[str, int]]


def evaluate_precision_gold(pairs: list[dict[str, str]]) -> GoldMetrics:
    matrix = {"true_positive": 0, "false_positive": 0, "true_negative": 0, "false_negative": 0}
    category_confusion: dict[str, dict[str, int]] = {}
    predicted_same_count = 0
    for pair in pairs:
        predicted_same = deterministic_same_hint(pair["left"], pair["right"])
        expected_same = pair["label"] == "SAME"
        if predicted_same:
            predicted_same_count += 1
        bucket = (
            "true_positive" if predicted_same and expected_same
            else "false_positive" if predicted_same
            else "false_negative" if expected_same
            else "true_negative"
        )
        matrix[bucket] += 1
        category = str(pair.get("category") or "uncategorized")
        category_matrix = category_confusion.setdefault(
            category, {key: 0 for key in matrix}
        )
        category_matrix[bucket] += 1
    precision = matrix["true_positive"] / predicted_same_count if predicted_same_count else 1.0
    positive_count = matrix["true_positive"] + matrix["false_negative"]
    same_recall = matrix["true_positive"] / positive_count if positive_count else 1.0
    return GoldMetrics(
        pair_count=len(pairs),
        predicted_same_count=predicted_same_count,
        true_positive_count=matrix["true_positive"],
        false_merge_count=matrix["false_positive"],
        precision=precision,
        same_recall=same_recall,
        confusion_matrix=matrix,
        category_confusion=category_confusion,
    )
