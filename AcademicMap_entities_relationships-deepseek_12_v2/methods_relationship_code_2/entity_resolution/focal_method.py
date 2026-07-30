from __future__ import annotations

import re
from typing import Any

_COREFERENCE_FORMS = (
    "our method",
    "our framework",
    "the proposed model",
    "this approach",
)
_INTRODUCTION = re.compile(
    r"\bwe\s+(?:also\s+)?(?:propose|present|introduce)\b", re.IGNORECASE
)


def _sentences(record: dict[str, Any]) -> list[str]:
    title = str(record.get("title") or "").strip()
    abstract = str(record.get("abstract") or record.get("summary") or "").strip()
    text = title
    if title and abstract:
        text += (" " if title.endswith((".", "!", "?", "。", "！", "？")) else ". ")
    text += abstract
    return [
        value.strip()
        for value in re.split(r"(?<=[.!?。！？])\s+|[\r\n]+", text)
        if value.strip()
    ]


def resolve_focal_method_coreferences(
    record: dict[str, Any], entities: list[dict[str, str]]
) -> dict[str, Any]:
    candidates = [
        item for item in entities
        if str(item.get("type") or "") in {"Method", "Model"}
        and str(item.get("name") or "").strip()
    ]
    sentences = _sentences(record)
    introduced: list[tuple[dict[str, str], str]] = []
    for sentence in sentences:
        if not _INTRODUCTION.search(sentence):
            continue
        for candidate in candidates:
            name = str(candidate["name"])
            if re.search(re.escape(name), sentence, flags=re.IGNORECASE):
                introduced.append((candidate, sentence))
    unique = {
        (str(candidate["name"]).casefold(), str(candidate["type"])): (candidate, sentence)
        for candidate, sentence in introduced
    }
    if len(unique) != 1:
        return {"focal_method_name": "", "focal_method_type": "", "coreferences": []}
    candidate, introduction = next(iter(unique.values()))
    coreferences: list[dict[str, Any]] = []
    for sentence in sentences:
        for surface_form in _COREFERENCE_FORMS:
            if not re.search(rf"\b{re.escape(surface_form)}\b", sentence, flags=re.IGNORECASE):
                continue
            coreferences.append(
                {
                    "surface_form": surface_form,
                    "resolved_entity_name": str(candidate["name"]),
                    "resolved_entity_id": "",
                    "resolution_rule": "explicit_we_propose_then_coreference",
                    "supporting_sentence": sentence,
                    "introduction_sentence": introduction,
                    "confidence": 1.0,
                }
            )
    return {
        "focal_method_name": str(candidate["name"]),
        "focal_method_type": str(candidate["type"]),
        "coreferences": coreferences,
    }
