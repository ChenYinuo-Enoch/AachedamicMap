from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .cache import VALID_DECISIONS
from .candidates import acronym
from .profiles import EntityProfile
from .validation import surface_key


@dataclass(frozen=True)
class RuleDecision:
    label: str
    source: str


def approved_decision_key(
    *,
    entity_type: str,
    left_name: str,
    right_name: str,
    left_profile_sha256: str,
    right_profile_sha256: str,
) -> str:
    entities = sorted(
        [
            (left_name.casefold(), left_profile_sha256),
            (right_name.casefold(), right_profile_sha256),
        ]
    )
    payload = {"entity_type": entity_type, "entities": entities}
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def approved_name_decision_key(*, entity_type: str, left_name: str, right_name: str) -> str:
    names = sorted((surface_key(left_name), surface_key(right_name)))
    return f"name:{entity_type}:{names[0]}:{names[1]}"


def load_approved_entity_decisions(path: str | Path) -> dict[str, str]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Approved entity decision file is missing: {source}")
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    entries = payload.get("decisions") or []
    if not isinstance(entries, list):
        raise ValueError("approved entity decisions must be a list")
    result: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("approved entity decision entries must be mappings")
        label = str(entry.get("decision") or "").upper()
        if label not in VALID_DECISIONS:
            raise ValueError(f"Invalid approved entity decision: {label!r}")
        key = str(entry.get("approval_key") or "").strip()
        if not key:
            key = approved_decision_key(
                entity_type=str(entry.get("entity_type") or ""),
                left_name=str(entry.get("left_name") or ""),
                right_name=str(entry.get("right_name") or ""),
                left_profile_sha256=str(entry.get("left_profile_sha256") or ""),
                right_profile_sha256=str(entry.get("right_profile_sha256") or ""),
            )
        result[key] = label
        if entry.get("left_name") and entry.get("right_name"):
            result[
                approved_name_decision_key(
                    entity_type=str(entry.get("entity_type") or ""),
                    left_name=str(entry.get("left_name") or ""),
                    right_name=str(entry.get("right_name") or ""),
                )
            ] = label
    return result


def _explicit_textual_abbreviation(
    left: EntityProfile, right: EntityProfile
) -> bool:
    if left.entity_type != right.entity_type or not (left.paper_ids & right.paper_ids):
        return False
    for short, long in ((left.name, right.name), (right.name, left.name)):
        compact = re.sub(r"[^A-Za-z0-9]", "", short).upper()
        if not compact or acronym(long) != compact:
            continue
        long_pattern = r"\s+".join(re.escape(part) for part in long.split())
        short_pattern = re.escape(short)
        patterns = (
            rf"\b{long_pattern}\s*\(\s*{short_pattern}\s*\)",
            rf"\b{short_pattern}\s*\(\s*{long_pattern}\s*\)",
        )
        contexts = "\n".join(left.contexts + right.contexts)
        if any(re.search(pattern, contexts, flags=re.IGNORECASE) for pattern in patterns):
            return True
    return False


def _regular_singular(value: str) -> str:
    token = value.casefold()
    if len(token) > 4 and token.endswith("ies") and not token.endswith("eies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es") and token[-3:-2] in {"s", "x", "z"}:
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _regular_plural_pair(left: str, right: str) -> bool:
    left_tokens = re.findall(r"[A-Za-z0-9]+", left)
    right_tokens = re.findall(r"[A-Za-z0-9]+", right)
    if len(left_tokens) != len(right_tokens) or not left_tokens:
        return False
    if [token.casefold() for token in left_tokens[:-1]] != [
        token.casefold() for token in right_tokens[:-1]
    ]:
        return False
    left_last = left_tokens[-1]
    right_last = right_tokens[-1]
    return left_last.casefold() != right_last.casefold() and (
        _regular_singular(left_last) == _regular_singular(right_last)
    )


def _version_tokens(value: str) -> tuple[str, ...]:
    return tuple(
        token.casefold()
        for token in re.findall(
            r"(?i)(?<![A-Za-z0-9])(?:v(?:ersion)?\s*)?\d+(?:\.\d+)*"
            r"|(?<=[A-Za-z])\d+(?:\.\d+)*\b|\b[234]d\b",
            value,
        )
    )


def _without_version_tokens(value: str) -> str:
    cleaned = re.sub(
        r"(?i)(?<![A-Za-z0-9])(?:v(?:ersion)?\s*)?\d+(?:\.\d+)*"
        r"|(?<=[A-Za-z])\d+(?:\.\d+)*\b|\b[234]d\b",
        "",
        value,
    )
    return surface_key(cleaned)


def resolve_with_rules(
    left: EntityProfile,
    right: EntityProfile,
    *,
    approved_decisions: dict[str, str],
    trusted_registry_same: bool = False,
) -> RuleDecision | None:
    if left.entity_type != right.entity_type:
        return RuleDecision("DIFFERENT", "core_type_conflict")
    approved_key = approved_decision_key(
        entity_type=left.entity_type,
        left_name=left.name,
        right_name=right.name,
        left_profile_sha256=left.profile_hash(),
        right_profile_sha256=right.profile_hash(),
    )
    if approved_key in approved_decisions:
        return RuleDecision(approved_decisions[approved_key], "human_approval")
    approved_name_key = approved_name_decision_key(
        entity_type=left.entity_type, left_name=left.name, right_name=right.name
    )
    if approved_name_key in approved_decisions:
        return RuleDecision(approved_decisions[approved_name_key], "human_approval")
    if trusted_registry_same:
        return RuleDecision("SAME", "trusted_registry_identity")
    if surface_key(left.name) == surface_key(right.name):
        return RuleDecision("SAME", "surface_equivalence")
    if _explicit_textual_abbreviation(left, right):
        return RuleDecision("SAME", "explicit_textual_abbreviation")
    left_versions = _version_tokens(left.name)
    right_versions = _version_tokens(right.name)
    if (
        left_versions != right_versions
        and (left_versions or right_versions)
        and _without_version_tokens(left.name) == _without_version_tokens(right.name)
    ):
        return RuleDecision("DIFFERENT", "version_or_dimension_conflict")
    if (
        left.paper_ids & right.paper_ids
        and not left_versions
        and not right_versions
        and _regular_plural_pair(left.name, right.name)
    ):
        return RuleDecision("SAME", "same_paper_regular_plural")
    return None
