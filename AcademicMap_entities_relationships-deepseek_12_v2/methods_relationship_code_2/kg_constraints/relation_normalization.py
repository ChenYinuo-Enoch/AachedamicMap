from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

import yaml

from .cache import RelationDecisionCache
from .candidates import cosine_similarity
from .embeddings import EmbeddingProvider, load_cached_text_embeddings
from .schema import SchemaCatalog, canonical_relation_key


RELATION_REVIEW_PROMPT = """You normalize one evidence-backed academic knowledge-graph relation.
Choose exactly one relation from the supplied candidate list, or return REJECT or AMBIGUOUS.
The candidate list has already been restricted by source/target Domain and Range.
Return only the exact relation key, REJECT, or AMBIGUOUS. Do not explain."""

RelationReviewProvider = Callable[[dict[str, Any], list[dict[str, str]]], str]


def _metrics_call(name: str, *args: Any, **kwargs: Any) -> None:
    try:
        module = __import__("llm_output_utils", fromlist=[name])
        getattr(module, name)(*args, **kwargs)
    except (ImportError, AttributeError):
        return


def _default_provider(
    *,
    model: str,
    base_url: str,
    api_key: str,
    request_timeout: int,
    max_retries: int,
    retry_base_delay: float,
    retry_max_delay: float,
) -> RelationReviewProvider:
    from openai import OpenAI

    client = OpenAI(base_url=base_url or None, api_key=api_key or "not-stored")

    def review(item: dict[str, Any], candidates: list[dict[str, str]]) -> str:
        allowed = {candidate["relation"] for candidate in candidates}
        prompt = (
            RELATION_REVIEW_PROMPT
            + "\n\nRELATION INSTANCE\n"
            + json.dumps(
                {
                    "source": item.get("source"),
                    "source_type": item.get("source_type"),
                    "original_relation": item.get("original_relation"),
                    "target": item.get("target"),
                    "target_type": item.get("target_type"),
                    "evidence": item.get("evidence"),
                    "candidates": candidates,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        _metrics_call("record_logical_request")
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                _metrics_call("record_http_attempt", retry=attempt > 1)
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=32,
                    timeout=request_timeout,
                )
                _metrics_call("record_token_usage", response)
                content = str(response.choices[0].message.content or "").strip()
                normalized = canonical_relation_key(content)
                if content.upper() in {"REJECT", "AMBIGUOUS"}:
                    choice = content.upper()
                elif normalized in allowed:
                    choice = normalized
                else:
                    raise ValueError("Relation review returned a value outside the candidate list")
                _metrics_call("record_request_success")
                return choice
            except Exception as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                time.sleep(min(retry_base_delay * (2 ** (attempt - 1)), retry_max_delay))
        _metrics_call("record_request_failure")
        assert last_error is not None
        raise last_error

    return review


def _candidate_relations(
    item: dict[str, Any],
    schema: SchemaCatalog,
    limit: int,
    *,
    query_vector: list[float] | None = None,
    schema_vectors: dict[str, list[float]] | None = None,
) -> list[dict[str, Any]]:
    source_type = str(item.get("source_type") or "")
    target_type = str(item.get("target_type") or "")
    original = str(item.get("original_relation") or item.get("relation") or "")
    original_surface = original.replace("_", " ").casefold()
    ranked: list[tuple[float, str, str, str]] = []
    for relation in schema.compatible_relations(source_type, target_type):
        spec = schema.relation_types[relation]
        definition = re.sub(r"\s+", " ", str(spec.get("definition") or "")).strip()
        relation_surface = relation.replace("_", " ")
        lexical_score = max(
            SequenceMatcher(None, original_surface, relation_surface.casefold()).ratio(),
            SequenceMatcher(None, original_surface, definition.casefold()[:160]).ratio(),
        )
        if query_vector is not None and schema_vectors and relation in schema_vectors:
            score = cosine_similarity(query_vector, schema_vectors[relation])
            score_kind = "embedding"
        else:
            score = lexical_score
            score_kind = "lexical_fallback"
        ranked.append((score, relation, definition, score_kind))
    ranked.sort(key=lambda value: (-value[0], value[1]))
    return [
        {
            "relation": relation,
            "definition": definition,
            "score": round(score, 6),
            "score_kind": score_kind,
        }
        for score, relation, definition, score_kind in ranked[: max(1, limit)]
    ]


def _load_relation_aliases(
    path: str | Path | None, schema: SchemaCatalog
) -> dict[str, str]:
    if not path:
        return {}
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Relation alias file is missing: {source}")
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    aliases = payload.get("relation_aliases") or {}
    if not isinstance(aliases, dict):
        raise ValueError("relation_aliases must be a mapping")
    result: dict[str, str] = {}
    for raw_alias, raw_relation in aliases.items():
        alias = canonical_relation_key(str(raw_alias or ""))
        relation = canonical_relation_key(str(raw_relation or ""))
        if not alias or not schema.relation_allowed(relation):
            raise ValueError(f"Invalid relation alias: {raw_alias!r} -> {raw_relation!r}")
        result[alias] = relation
    return result


def _schema_embedding_text(relation: str, spec: dict[str, Any]) -> str:
    return (
        f"Relation: {relation.replace('_', ' ')}\n"
        f"Definition: {str(spec.get('definition') or '').strip()}\n"
        f"Domain: {', '.join(str(value) for value in spec.get('domain') or [])}\n"
        f"Range: {', '.join(str(value) for value in spec.get('range') or [])}"
    )


def _query_embedding_text(item: dict[str, Any]) -> str:
    return (
        "Relation expression: "
        f"{str(item.get('original_relation') or item.get('relation') or '')}\n"
        f"Evidence: {str(item.get('evidence_text') or item.get('evidence') or '')}\n"
        f"Source type: {str(item.get('source_type') or '')}\n"
        f"Target type: {str(item.get('target_type') or '')}"
    )


@dataclass
class RelationNormalizationResult:
    progress: dict[str, Any]
    quarantine: list[dict[str, Any]]
    recovered: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    cache_hits: int
    failures: int
    alias_mapped: int = 0
    embedding_stats: dict[str, Any] | None = None
    embedding_error: str = ""

    def report(self) -> dict[str, Any]:
        return {
            "reviewed_count": len(self.decisions),
            "recovered_count": len(self.recovered),
            "cache_hits": self.cache_hits,
            "failures": self.failures,
            "alias_mapped": self.alias_mapped,
            "embedding": self.embedding_stats or {},
            "embedding_error": self.embedding_error,
            "decisions": self.decisions,
        }


def review_ambiguous_relations(
    progress: dict[str, Any],
    quarantine: list[dict[str, Any]],
    *,
    schema: SchemaCatalog,
    cache_path: str | Path,
    candidate_limit: int,
    model: str,
    schema_version: str,
    algorithm_version: str,
    base_url: str,
    api_key: str,
    request_timeout: int,
    max_retries: int,
    retry_base_delay: float,
    retry_max_delay: float,
    provider: RelationReviewProvider | None = None,
    aliases_path: str | Path | None = None,
    embedding_cache_path: str | Path | None = None,
    embedding_model: str = "",
    embedding_base_url: str = "",
    embedding_api_key: str = "",
    embedding_provider: EmbeddingProvider | None = None,
) -> RelationNormalizationResult:
    updated = copy.deepcopy(progress)
    remaining: list[dict[str, Any]] = []
    recovered: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    runtime: dict[str, str] = {}
    cache_hits = 0
    failures = 0
    alias_mapped = 0
    active = provider
    prompt_sha256 = hashlib.sha256(RELATION_REVIEW_PROMPT.encode("utf-8")).hexdigest()
    aliases = _load_relation_aliases(aliases_path, schema)
    schema_vectors: dict[str, list[float]] = {}
    query_vectors: dict[str, list[float]] = {}
    embedding_stats: dict[str, Any] = {}
    embedding_error = ""

    eligible = {
        str(index): item
        for index, item in enumerate(quarantine)
        if set(item.get("failed_rules") or []) == {"unknown_relation"}
        and canonical_relation_key(str(item.get("original_relation") or "")) not in aliases
    }
    if embedding_cache_path and embedding_model and eligible:
        try:
            schema_vectors, schema_stats = load_cached_text_embeddings(
                {
                    relation: _schema_embedding_text(relation, spec)
                    for relation, spec in schema.relation_types.items()
                },
                namespace=f"relation-schema:{schema_version}:{algorithm_version}",
                cache_path=embedding_cache_path,
                model=embedding_model,
                base_url=embedding_base_url,
                api_key=embedding_api_key,
                request_timeout=request_timeout,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay,
                provider=embedding_provider,
            )
            query_vectors, query_stats = load_cached_text_embeddings(
                {key: _query_embedding_text(item) for key, item in eligible.items()},
                namespace=f"relation-query:{schema_version}:{algorithm_version}",
                cache_path=embedding_cache_path,
                model=embedding_model,
                base_url=embedding_base_url,
                api_key=embedding_api_key,
                request_timeout=request_timeout,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay,
                provider=embedding_provider,
            )
            embedding_stats = {"schema": schema_stats, "queries": query_stats}
        except Exception as exc:
            embedding_error = f"{type(exc).__name__}: {str(exc)[:500]}"

    def active_provider() -> RelationReviewProvider:
        nonlocal active
        if active is None:
            active = _default_provider(
                model=model,
                base_url=base_url,
                api_key=api_key,
                request_timeout=request_timeout,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay,
            )
        return active

    with RelationDecisionCache(cache_path) as cache:
        for item_index, item in enumerate(quarantine):
            failed_rules = set(item.get("failed_rules") or [])
            if failed_rules != {"unknown_relation"}:
                remaining.append(item)
                continue
            original_key = canonical_relation_key(
                str(item.get("original_relation") or item.get("relation") or "")
            )
            alias_choice = aliases.get(original_key, "")
            if alias_choice and not schema.domain_range_valid(
                alias_choice,
                str(item.get("source_type") or ""),
                str(item.get("target_type") or ""),
            ):
                alias_choice = ""
            candidates = _candidate_relations(
                item,
                schema,
                candidate_limit,
                query_vector=query_vectors.get(str(item_index)),
                schema_vectors=schema_vectors,
            )
            if alias_choice and all(
                candidate["relation"] != alias_choice for candidate in candidates
            ):
                candidates.insert(
                    0,
                    {
                        "relation": alias_choice,
                        "definition": str(
                            schema.relation_types[alias_choice].get("definition") or ""
                        ),
                        "score": 1.0,
                        "score_kind": "approved_alias",
                    },
                )
            allowed = {candidate["relation"] for candidate in candidates}
            if not candidates:
                remaining.append(item)
                continue
            evidence = str(item.get("evidence") or "")
            cache_key = RelationDecisionCache.key(
                model=model,
                original_relation=str(item.get("original_relation") or ""),
                source_name=str(item.get("source") or ""),
                target_name=str(item.get("target") or ""),
                source_type=str(item.get("source_type") or ""),
                target_type=str(item.get("target_type") or ""),
                evidence_sha256=hashlib.sha256(evidence.encode("utf-8")).hexdigest(),
                candidates=sorted(allowed),
                schema_version=schema_version,
                prompt_sha256=prompt_sha256,
                algorithm_version=algorithm_version,
            )
            source = "relation_alias" if alias_choice else "llm"
            error = ""
            if alias_choice:
                choice = alias_choice
                alias_mapped += 1
            elif cache_key in runtime:
                choice = runtime[cache_key]
                source = "runtime_cache"
                cache_hits += 1
                _metrics_call("record_cache_hit")
            else:
                cached = cache.get(cache_key, allowed)
                if cached:
                    choice = cached
                    runtime[cache_key] = choice
                    source = "persistent_cache"
                    cache_hits += 1
                    _metrics_call("record_cache_hit")
                else:
                    try:
                        choice = str(active_provider()(item, candidates)).strip()
                        choice = choice.upper() if choice.upper() in {"REJECT", "AMBIGUOUS"} else canonical_relation_key(choice)
                        if choice not in allowed | {"REJECT", "AMBIGUOUS"}:
                            raise ValueError("Relation review selected a value outside the candidates")
                        cache.put(
                            cache_key,
                            model=model,
                            original_relation=str(item.get("original_relation") or ""),
                            source_type=str(item.get("source_type") or ""),
                            target_type=str(item.get("target_type") or ""),
                            mapped_relation=choice,
                        )
                        runtime[cache_key] = choice
                    except Exception as exc:
                        choice = "AMBIGUOUS"
                        source = "llm_failure_fallback"
                        error = f"{type(exc).__name__}: {str(exc)[:300]}"
                        failures += 1
            decision = {
                "theme": item.get("theme"),
                "paper_id": item.get("paper_id"),
                "source": item.get("source"),
                "original_relation": item.get("original_relation"),
                "target": item.get("target"),
                "candidates": candidates,
                "decision": choice,
                "decision_source": source,
                "cache_key": cache_key,
                "error": error,
            }
            decisions.append(decision)
            if choice not in allowed:
                kept = copy.deepcopy(item)
                kept["relation_review"] = decision
                remaining.append(kept)
                continue
            raw = copy.deepcopy(item.get("original") or {})
            raw.update(
                {
                    "source": item.get("source"),
                    "source_type": item.get("source_type"),
                    "target": item.get("target"),
                    "target_type": item.get("target_type"),
                    "relation": choice,
                    "canonical_relation": choice,
                    "original_relation": item.get("original_relation"),
                    "relation_mapping_reason": (
                        "approved_relation_alias"
                        if source == "relation_alias"
                        else "llm_domain_range_embedding_top5_review"
                    ),
                    "paper_id": item.get("paper_id"),
                    "paper_ids": [item.get("paper_id")],
                    "constraint_warnings": item.get("warnings") or [],
                    "relation_review_cache_key": cache_key,
                    "submitted_evidence": item.get("submitted_evidence"),
                    "evidence_text": item.get("evidence_text"),
                    "evidence_locations": item.get("evidence_locations") or [],
                }
            )
            recovered.append({**raw, "theme": item.get("theme")})
            updated.setdefault("all_structured_relationships", []).append(raw)
            statement = str(raw.get("statement") or "").strip()
            if not statement:
                statement = (
                    f"{raw.get('source', '')} {choice.replace('_', ' ')} "
                    f"{raw.get('target', '')}."
                )
            updated.setdefault("all_relationships", []).append(statement)

    updated["quarantined_relationships"] = remaining
    return RelationNormalizationResult(
        progress=updated,
        quarantine=remaining,
        recovered=recovered,
        decisions=decisions,
        cache_hits=cache_hits,
        failures=failures,
        alias_mapped=alias_mapped,
        embedding_stats=embedding_stats,
        embedding_error=embedding_error,
    )
