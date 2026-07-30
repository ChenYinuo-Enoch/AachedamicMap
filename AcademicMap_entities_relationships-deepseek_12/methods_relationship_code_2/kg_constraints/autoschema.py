from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from typing import Any, Callable

from .config import ConstraintConfig
from .profiles import EntityProfile
from .validation import normalized_text


SchemaSuggestionProvider = Callable[[dict[str, Any]], dict[str, Any]]
GENERIC_RELATIONS = {"uses", "acts_on", "addresses"}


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
) -> SchemaSuggestionProvider:
    from openai import OpenAI

    client = OpenAI(base_url=base_url or None, api_key=api_key or "not-stored")

    def suggest(candidate: dict[str, Any]) -> dict[str, Any]:
        _metrics_call("record_logical_request")
        last_error: Exception | None = None
        prompt = (
            "You propose a conservative schema extension for an academic knowledge graph. "
            "Return one JSON object with keys name, definition, parent, domain, range. "
            "Do not invent unsupported semantics. Candidate evidence:\n"
            + json.dumps(candidate, ensure_ascii=False, sort_keys=True)
        )
        for attempt in range(1, max_retries + 1):
            try:
                _metrics_call("record_http_attempt", retry=attempt > 1)
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=500,
                    timeout=request_timeout,
                )
                _metrics_call("record_token_usage", response)
                content = str(response.choices[0].message.content or "").strip()
                match = re.search(r"\{.*\}", content, flags=re.DOTALL)
                if not match:
                    raise ValueError("Schema suggestion did not contain a JSON object")
                payload = json.loads(match.group(0))
                if not isinstance(payload, dict):
                    raise ValueError("Schema suggestion JSON must be an object")
                _metrics_call("record_request_success")
                return payload
            except Exception as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                time.sleep(min(retry_base_delay * (2 ** (attempt - 1)), retry_max_delay))
        _metrics_call("record_request_failure")
        assert last_error is not None
        raise last_error

    return suggest


def _relation_candidates(
    quarantine: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    config: ConstraintConfig,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in quarantine:
        if "unknown_relation" not in set(item.get("failed_rules") or []):
            continue
        key = normalized_text(str(item.get("original_relation") or item.get("relation") or ""))
        if key:
            grouped[f"unmapped:{key}"].append(item)

    for relation in relationships:
        canonical = str(relation.get("canonical_relation") or relation.get("relation") or "")
        if canonical in GENERIC_RELATIONS:
            pair = f"{relation.get('source_type', '')}->{relation.get('target_type', '')}"
            grouped[f"generic:{canonical}:{pair}"].append(relation)

    candidates: list[dict[str, Any]] = []
    for key, items in sorted(grouped.items()):
        paper_ids = {
            str(paper_id)
            for item in items
            for paper_id in (
                item.get("paper_ids")
                or ([item.get("paper_id")] if item.get("paper_id") else [])
            )
            if str(paper_id or "").strip()
        }
        evidence_passes = sum(
            "evidence_not_in_title_or_abstract" not in set(item.get("failed_rules") or [])
            for item in items
        )
        type_pairs = Counter(
            (
                str(item.get("source_type") or ""),
                str(item.get("target_type") or ""),
            )
            for item in items
        )
        dominant_pair, dominant_count = type_pairs.most_common(1)[0] if type_pairs else (("", ""), 0)
        evidence_rate = evidence_passes / len(items) if items else 0.0
        domain_range_rate = dominant_count / len(items) if items else 0.0
        mean_similarity = 1.0
        qualified = (
            len(paper_ids) >= config.relation_candidate_min_papers
            and evidence_rate >= config.schema_evidence_pass_rate
            and domain_range_rate >= config.schema_domain_range_rate
            and mean_similarity >= config.schema_mean_similarity
        )
        candidates.append(
            {
                "candidate_kind": "relation",
                "candidate_key": key,
                "source_expression": str(
                    items[0].get("original_relation") or items[0].get("relation") or ""
                ),
                "support_count": len(items),
                "paper_count": len(paper_ids),
                "paper_ids": sorted(paper_ids),
                "evidence_pass_rate": round(evidence_rate, 6),
                "domain_range_consistency": round(domain_range_rate, 6),
                "mean_cluster_similarity": mean_similarity,
                "dominant_domain": dominant_pair[0],
                "dominant_range": dominant_pair[1],
                "qualified": qualified,
                "status": "awaiting_human_approval",
                "examples": [
                    {
                        "source": item.get("source"),
                        "relation": item.get("original_relation") or item.get("relation"),
                        "target": item.get("target"),
                        "evidence": item.get("evidence"),
                    }
                    for item in items[:5]
                ],
            }
        )
    return candidates


def _subtype_candidates(
    profiles: list[EntityProfile],
    config: ConstraintConfig,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[EntityProfile]] = defaultdict(list)
    stopwords = {"model", "method", "task", "system", "framework", "network", "approach"}
    for profile in profiles:
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9-]+", profile.name.casefold())
        if len(tokens) < 2:
            continue
        descriptor = next((token for token in reversed(tokens) if token not in stopwords), "")
        if descriptor:
            grouped[(profile.entity_type, descriptor)].append(profile)

    candidates: list[dict[str, Any]] = []
    for (core_type, descriptor), members in sorted(grouped.items()):
        mention_count = sum(member.mention_count for member in members)
        paper_ids = set().union(*(member.paper_ids for member in members))
        if mention_count < config.subtype_candidate_min_mentions:
            continue
        qualified = len(paper_ids) >= config.subtype_candidate_min_papers
        candidates.append(
            {
                "candidate_kind": "entity_subtype",
                "candidate_key": f"subtype:{core_type}:{descriptor}",
                "suggested_local_name": descriptor.replace("-", " ").title(),
                "parent_type": core_type,
                "mention_count": mention_count,
                "paper_count": len(paper_ids),
                "paper_ids": sorted(paper_ids),
                "member_count": len(members),
                "members": [member.name for member in members[:20]],
                "qualified": qualified,
                "status": "awaiting_human_approval",
            }
        )
    return candidates


def collect_schema_observations(
    *,
    quarantine: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    profiles: list[EntityProfile],
    config: ConstraintConfig,
) -> dict[str, Any]:
    observations = _relation_candidates(quarantine, relationships, config)
    observations.extend(_subtype_candidates(profiles, config))
    return {
        "observations": observations,
        "observation_count": len(observations),
        "qualified_count": sum(bool(item.get("qualified")) for item in observations),
        "ontology_modified": False,
        "llm_calls": 0,
    }


def evolve_schema_observations(
    observations: dict[str, Any],
    *,
    mode: str,
    llm_settings: dict[str, Any],
    suggestion_provider: SchemaSuggestionProvider | None = None,
) -> dict[str, Any]:
    candidates = [
        dict(item)
        for item in observations.get("observations") or []
        if isinstance(item, dict)
    ]
    llm_calls = 0
    llm_failures = 0
    if mode == "llm":
        provider = suggestion_provider or _default_provider(
            model=str(llm_settings.get("model") or ""),
            base_url=str(llm_settings.get("base_url") or ""),
            api_key=str(llm_settings.get("api_key") or ""),
            request_timeout=int(
                llm_settings.get("request_timeout")
                or llm_settings.get("timeout")
                or 300
            ),
            max_retries=int(llm_settings.get("max_retries") or 3),
            retry_base_delay=float(llm_settings.get("retry_base_delay") or 2.0),
            retry_max_delay=float(llm_settings.get("retry_max_delay") or 30.0),
        )
        for candidate in candidates:
            if not candidate.get("qualified"):
                continue
            llm_calls += 1
            try:
                candidate["llm_suggestion"] = provider(candidate)
            except Exception as exc:
                llm_failures += 1
                candidate["llm_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return {
        "mode": mode,
        "candidates": candidates,
        "candidate_count": len(candidates),
        "qualified_count": sum(bool(item.get("qualified")) for item in candidates),
        "llm_calls": llm_calls,
        "llm_failures": llm_failures,
        "ontology_modified": False,
        "approval_file_required": True,
    }


def discover_schema_candidates(
    *,
    quarantine: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    profiles: list[EntityProfile],
    config: ConstraintConfig,
    llm_settings: dict[str, Any],
    suggestion_provider: SchemaSuggestionProvider | None = None,
) -> dict[str, Any]:
    if config.schema_discovery_mode == "off":
        return {
            "mode": "off",
            "candidates": [],
            "qualified_count": 0,
            "ontology_modified": False,
        }
    observations = collect_schema_observations(
        quarantine=quarantine,
        relationships=relationships,
        profiles=profiles,
        config=config,
    )
    candidates = observations["observations"]
    llm_calls = 0
    llm_failures = 0
    if config.schema_discovery_mode == "llm":
        provider = suggestion_provider or _default_provider(
            model=str(llm_settings.get("model") or ""),
            base_url=str(llm_settings.get("base_url") or ""),
            api_key=str(llm_settings.get("api_key") or ""),
            request_timeout=int(
                llm_settings.get("request_timeout") or llm_settings.get("timeout") or 300
            ),
            max_retries=config.llm_max_retries,
            retry_base_delay=config.llm_retry_base_delay,
            retry_max_delay=config.llm_retry_max_delay,
        )
        for candidate in candidates:
            if not candidate.get("qualified"):
                continue
            llm_calls += 1
            try:
                candidate["llm_suggestion"] = provider(candidate)
            except Exception as exc:
                llm_failures += 1
                candidate["llm_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return {
        "mode": config.schema_discovery_mode,
        "candidates": candidates,
        "candidate_count": len(candidates),
        "qualified_count": sum(bool(item.get("qualified")) for item in candidates),
        "llm_calls": llm_calls,
        "llm_failures": llm_failures,
        "ontology_modified": False,
        "approval_file_required": True,
    }
