from __future__ import annotations

import hashlib
import random
import re
import threading
import time
import unicodedata
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

from .cache import DecisionCache, VALID_DECISIONS
from .candidates import CandidateCluster
from .entity_rules import approved_decision_key, resolve_with_rules
from .precision_first import head_term_compatible, second_pass_contradiction
from .profiles import EntityProfile
from .validation import surface_key


EDC_SYSTEM_PROMPT = """You audit synonym resolution for an academic knowledge graph.
Compare two entities using their names, shared type, paper contexts, taxonomy, and graph neighbors.
Return exactly one uppercase label and nothing else:
SAME
BROADER
NARROWER
RELATED
DIFFERENT
AMBIGUOUS

SAME means both names denote exactly the same real entity in these contexts. Name or embedding
similarity, co-occurrence, and belonging to the same research area are not enough. Use AMBIGUOUS
when the supplied evidence cannot support a reliable decision."""

EDC_USER_PROMPT_TEMPLATE = "ENTITY A\n{left}\n\nENTITY B\n{right}"

DecisionProvider = Callable[[EntityProfile, EntityProfile], str]
_RUNTIME_DECISIONS: dict[str, str] = {}
_RUNTIME_LOCK = threading.RLock()


def clear_runtime_decisions() -> None:
    with _RUNTIME_LOCK:
        _RUNTIME_DECISIONS.clear()


def _metrics_call(name: str, *args: Any, **kwargs: Any) -> None:
    try:
        module = __import__("llm_output_utils", fromlist=[name])
        getattr(module, name)(*args, **kwargs)
    except (ImportError, AttributeError):
        return


def _clean_response(value: str) -> str:
    text = str(value or "").strip()
    try:
        module = __import__("llm_output_utils", fromlist=["clean_reasoning_output"])
        text = str(module.clean_reasoning_output(text)).strip()
    except (ImportError, AttributeError):
        pass
    match = re.search(
        r"\b(SAME|BROADER|NARROWER|RELATED|DIFFERENT|AMBIGUOUS)\b",
        text.upper(),
    )
    return match.group(1) if match else ""


def _retry_after_seconds(exc: Exception) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return 0.0
    try:
        return max(
            0.0,
            min(float(headers.get("retry-after") or headers.get("Retry-After") or 0), 300.0),
        )
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _is_pressure_error(exc: Exception) -> bool:
    value = str(exc).casefold()
    status = getattr(exc, "status_code", None)
    return status in {429, 500, 502, 503, 504} or any(
        token in value for token in ("429", "timeout", "timed out", "500", "502", "503", "504")
    )


@dataclass(frozen=True)
class _ProviderOutcome:
    label: str
    fallback: bool = False
    pressure: bool = False
    cooldown: float = 0.0
    error: str = ""


def _default_decision_provider(
    *,
    model: str,
    base_url: str,
    api_key: str,
    request_timeout: int,
    max_retries: int,
    retry_base_delay: float,
    retry_max_delay: float,
) -> Callable[[EntityProfile, EntityProfile], _ProviderOutcome]:
    from openai import OpenAI

    local = threading.local()
    cooldown_lock = threading.Lock()
    cooldown_until = 0.0

    def client() -> Any:
        active = getattr(local, "client", None)
        if active is None:
            active = OpenAI(base_url=base_url or None, api_key=api_key or "not-stored")
            local.client = active
        return active

    def decide(left: EntityProfile, right: EntityProfile) -> _ProviderOutcome:
        nonlocal cooldown_until
        user_prompt = EDC_USER_PROMPT_TEMPLATE.format(
            left=left.embedding_text(),
            right=right.embedding_text(),
        )
        _metrics_call("record_logical_request")
        pressure = False
        largest_cooldown = 0.0
        last_error = ""
        for attempt in range(1, max_retries + 1):
            with cooldown_lock:
                remaining = cooldown_until - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            try:
                _metrics_call("record_http_attempt", retry=attempt > 1)
                response = client().chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": EDC_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0,
                    top_p=1,
                    seed=42,
                    extra_body={"top_k": 1},
                    max_tokens=512,
                    timeout=request_timeout,
                )
                _metrics_call("record_token_usage", response)
                message = response.choices[0].message
                raw = message.content or ""
                if not raw.strip():
                    for attr in ("reasoning", "reasoning_content", "thinking"):
                        alternate = getattr(message, attr, None)
                        if isinstance(alternate, str) and alternate.strip():
                            raw = alternate
                            break
                label = _clean_response(raw)
                if label not in VALID_DECISIONS:
                    raise ValueError("EDC response did not contain one valid decision label")
                _metrics_call("record_request_success")
                return _ProviderOutcome(
                    label=label,
                    pressure=pressure,
                    cooldown=largest_cooldown,
                )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
                pressured = _is_pressure_error(exc)
                pressure = pressure or pressured
                retry_after = _retry_after_seconds(exc)
                base = min(retry_base_delay * (2 ** (attempt - 1)) + random.random(), retry_max_delay)
                delay = max(base, retry_after)
                largest_cooldown = max(largest_cooldown, retry_after)
                if pressured:
                    with cooldown_lock:
                        cooldown_until = max(cooldown_until, time.monotonic() + delay)
                if attempt < max_retries:
                    time.sleep(delay)
        _metrics_call("record_request_failure")
        return _ProviderOutcome(
            label="AMBIGUOUS",
            fallback=True,
            pressure=pressure,
            cooldown=largest_cooldown,
            error=last_error,
        )

    return decide


def _looks_like_acronym(value: str) -> bool:
    letters = [character for character in str(value or "") if character.isalpha()]
    return 2 <= len(letters) <= 12 and all(character.isupper() for character in letters)


def _canonical_score(
    profile: EntityProfile,
    existing_names: set[tuple[str, str]],
    direct_degree: int,
) -> tuple[int, int, int, int, int, int, int, str]:
    compact_name = re.sub(
        r"[\W_]+",
        "",
        unicodedata.normalize("NFKC", profile.name).casefold(),
        flags=re.UNICODE,
    )
    existing = int(
        (surface_key(profile.name), profile.entity_type) in existing_names
        or (compact_name, profile.entity_type) in existing_names
    )
    full_name = int(not _looks_like_acronym(profile.name) and len(profile.name.split()) > 1)
    mixed_case = int(not profile.name.isupper() and not profile.name.islower())
    return (
        existing,
        direct_degree,
        full_name,
        len(profile.paper_ids),
        profile.mention_count,
        mixed_case,
        len(profile.name),
        profile.name.casefold(),
    )


@dataclass
class CanonicalizationResult:
    canonical_by_profile: dict[str, str]
    groups: dict[str, list[str]]
    alias_map: dict[str, str]
    decisions: list[dict[str, Any]]
    ambiguous_clusters: list[dict[str, Any]]
    cache_hits: int
    llm_failures: int
    review_queue: list[dict[str, Any]] = field(default_factory=list)
    rule_resolved_count: int = 0
    llm_reviewed_count: int = 0
    llm_request_count: int = 0
    final_concurrency: int = 0

    def report(self, profiles_by_key: dict[str, EntityProfile]) -> dict[str, Any]:
        count = len(self.decisions)
        return {
            "canonical_group_count": len(self.groups),
            "merged_profile_count": sum(max(0, len(values) - 1) for values in self.groups.values()),
            "alias_count": len(self.alias_map),
            "decision_count": count,
            "cache_hits": self.cache_hits,
            "llm_failures": self.llm_failures,
            "rule_resolved_count": self.rule_resolved_count,
            "llm_reviewed_count": self.llm_reviewed_count,
            "llm_request_count": self.llm_request_count,
            "manual_review_count": len(self.review_queue),
            "llm_avoidance_rate": round(self.rule_resolved_count / count, 6) if count else 1.0,
            "final_concurrency": self.final_concurrency,
            "decision_labels": {
                label: sum(item.get("decision") == label for item in self.decisions)
                for label in sorted(VALID_DECISIONS)
            },
            "groups": [
                {
                    "canonical": profiles_by_key[canonical].name,
                    "core_type": profiles_by_key[canonical].entity_type,
                    "members": [profiles_by_key[key].name for key in members],
                }
                for canonical, members in sorted(
                    self.groups.items(), key=lambda item: profiles_by_key[item[0]].name.casefold()
                )
            ],
            "ambiguous_clusters": self.ambiguous_clusters,
        }


def _candidate_pairs(clusters: list[CandidateCluster]) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for cluster in clusters:
        for left, right in combinations(sorted(set(cluster.member_keys)), 2):
            metadata = result.setdefault(
                (left, right),
                {
                    "cluster_ids": [],
                    "candidate_sources": [],
                    "name_similarity": None,
                    "profile_similarity": None,
                },
            )
            metadata["cluster_ids"].append(cluster.cluster_id)
            metadata["candidate_sources"].extend(cluster.source.split("+"))
            if cluster.name_similarity is not None:
                metadata["name_similarity"] = max(
                    cluster.name_similarity, metadata.get("name_similarity") or -1.0
                )
            if cluster.profile_similarity is not None:
                metadata["profile_similarity"] = max(
                    cluster.profile_similarity, metadata.get("profile_similarity") or -1.0
                )
    for metadata in result.values():
        metadata["cluster_ids"] = sorted(set(metadata["cluster_ids"]))
        metadata["candidate_sources"] = sorted(set(metadata["candidate_sources"]))
    return result


def _synthetic_key(prefix: str, left: EntityProfile, right: EntityProfile) -> str:
    keys = sorted((left.key, right.key))
    return hashlib.sha256(
        f"{prefix}\0{left.entity_type}\0{keys[0]}\0{keys[1]}".encode("utf-8")
    ).hexdigest()


def canonicalize_profiles(
    profiles: list[EntityProfile],
    clusters: list[CandidateCluster],
    *,
    existing_canonical_names: set[tuple[str, str]],
    cache_path: str | Path,
    cache_mode: str,
    model: str,
    schema_version: str,
    algorithm_version: str,
    rules_sha256: str,
    base_url: str,
    api_key: str,
    request_timeout: int,
    max_retries: int,
    retry_base_delay: float,
    retry_max_delay: float,
    pair_concurrency_min: int,
    pair_concurrency_max: int,
    decision_provider: DecisionProvider | None = None,
    resolution_mode: str = "rules_llm",
    approved_decisions: dict[str, str] | None = None,
    trusted_registry_pairs: set[tuple[str, str]] | None = None,
    existing_canonical_ids: dict[str, str] | None = None,
    existing_canonical_names_by_id: dict[str, str] | None = None,
    preserve_existing_groups: bool = False,
    auto_apply_llm_only_same: bool = False,
    profile_only_can_produce_same: bool = False,
    name_channel_required_for_same: bool = True,
    same_name_similarity_min: float = 0.90,
    same_profile_similarity_min: float = 0.75,
    require_head_term_compatibility: bool = True,
    require_second_pass_contradiction_check: bool = True,
    max_same_component_size: int = 5,
    fail_on_multiple_existing_canonical_ids: bool = True,
) -> CanonicalizationResult:
    profiles_by_key = {profile.key: profile for profile in profiles}
    canonical_by_profile = {profile.key: profile.key for profile in profiles}
    approved = approved_decisions or {}
    trusted_pairs = {tuple(sorted(pair)) for pair in (trusted_registry_pairs or set())}
    existing_ids = existing_canonical_ids or {}
    existing_names_by_id = existing_canonical_names_by_id or {}
    existing_representatives: dict[str, str] = {}
    if preserve_existing_groups:
        keys_by_id: dict[str, list[str]] = {}
        for profile_key, canonical_id in existing_ids.items():
            if canonical_id and profile_key in profiles_by_key:
                keys_by_id.setdefault(canonical_id, []).append(profile_key)
        for canonical_id, member_keys in keys_by_id.items():
            expected_name = str(existing_names_by_id.get(canonical_id) or "")
            representative = min(
                member_keys,
                key=lambda key: (
                    surface_key(profiles_by_key[key].name) != surface_key(expected_name),
                    profiles_by_key[key].name.casefold(),
                    key,
                ),
            )
            existing_representatives[canonical_id] = representative
            for member_key in member_keys:
                canonical_by_profile[member_key] = representative
    if resolution_mode not in {"off", "rules", "rules_llm"}:
        raise ValueError(f"Unsupported entity resolution mode: {resolution_mode}")
    pair_metadata = _candidate_pairs(clusters) if resolution_mode != "off" else {}
    prompt_sha256 = hashlib.sha256(
        f"{EDC_SYSTEM_PROMPT}\0{EDC_USER_PROMPT_TEMPLATE}".encode("utf-8")
    ).hexdigest()
    pair_labels: dict[tuple[str, str], str] = {}
    records: dict[tuple[str, str], dict[str, Any]] = {}
    unresolved: list[tuple[tuple[str, str], str]] = []
    cache_hits = 0
    rule_count = 0

    with DecisionCache(cache_path, cache_mode) as cache:
        for pair, metadata in sorted(pair_metadata.items()):
            left = profiles_by_key[pair[0]]
            right = profiles_by_key[pair[1]]
            rule = resolve_with_rules(
                left,
                right,
                approved_decisions=approved,
                trusted_registry_same=pair in trusted_pairs,
            )
            if rule is not None:
                label = rule.label
                source = rule.source
                cache_key = _synthetic_key(source, left, right)
                rule_count += 1
            elif resolution_mode == "rules":
                label = "AMBIGUOUS"
                source = "rules_only_unresolved"
                cache_key = _synthetic_key(source, left, right)
            else:
                cache_key = DecisionCache.key(
                    model=model,
                    entity_type=left.entity_type,
                    left_name=left.name,
                    right_name=right.name,
                    left_context_sha256=left.profile_hash(),
                    right_context_sha256=right.profile_hash(),
                    schema_version=schema_version,
                    prompt_sha256=prompt_sha256,
                    rules_sha256=rules_sha256,
                    algorithm_version=algorithm_version,
                )
                with _RUNTIME_LOCK:
                    cached = _RUNTIME_DECISIONS.get(cache_key)
                if cached is None:
                    cached = cache.get(cache_key)
                if cached:
                    label = cached
                    source = "cache"
                    cache_hits += 1
                    _metrics_call("record_cache_hits")
                    with _RUNTIME_LOCK:
                        _RUNTIME_DECISIONS[cache_key] = label
                else:
                    label = ""
                    source = "llm"
                    unresolved.append((pair, cache_key))
            pair_labels[pair] = label
            records[pair] = {
                "left_profile_key": left.key,
                "left": left.name,
                "right_profile_key": right.key,
                "right": right.name,
                "core_type": left.entity_type,
                "decision": label,
                "source": source,
                "decision_source": source,
                "candidate_sources": metadata["candidate_sources"],
                "cluster_ids": metadata["cluster_ids"],
                "name_similarity": metadata.get("name_similarity"),
                "profile_similarity": metadata.get("profile_similarity"),
                "left_profile_sha256": left.profile_hash(),
                "right_profile_sha256": right.profile_hash(),
                "approval_key": approved_decision_key(
                    entity_type=left.entity_type,
                    left_name=left.name,
                    right_name=right.name,
                    left_profile_sha256=left.profile_hash(),
                    right_profile_sha256=right.profile_hash(),
                ),
                "community_conflict": False,
                "merge_conflict": "",
                "cache_key": cache_key,
                "error": "",
                "applied": False,
            }

        default_provider = None
        if unresolved and decision_provider is None:
            default_provider = _default_decision_provider(
                model=model,
                base_url=base_url,
                api_key=api_key,
                request_timeout=request_timeout,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay,
            )

        def judge(pair: tuple[str, str]) -> _ProviderOutcome:
            left, right = profiles_by_key[pair[0]], profiles_by_key[pair[1]]
            if decision_provider is None:
                assert default_provider is not None
                return default_provider(left, right)
            _metrics_call("record_logical_request")
            try:
                label = _clean_response(decision_provider(left, right))
                if label not in VALID_DECISIONS:
                    raise ValueError(f"Invalid EDC decision: {label!r}")
                _metrics_call("record_request_success")
                return _ProviderOutcome(label=label)
            except Exception as exc:
                _metrics_call("record_request_failure")
                return _ProviderOutcome(
                    label="AMBIGUOUS",
                    fallback=True,
                    error=f"{type(exc).__name__}: {str(exc)[:300]}",
                )

        current_limit = max(1, min(pair_concurrency_min, pair_concurrency_max))
        max_workers = max(current_limit, pair_concurrency_max)
        success_streak = 0
        llm_failures = 0
        if unresolved:
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="multiview-pair") as pool:
                source = iter(unresolved)
                active: dict[Any, tuple[tuple[str, str], str]] = {}
                exhausted = False
                while active or not exhausted:
                    while not exhausted and len(active) < current_limit:
                        try:
                            item = next(source)
                        except StopIteration:
                            exhausted = True
                            break
                        active[pool.submit(judge, item[0])] = item
                    if not active:
                        continue
                    done, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in done:
                        pair, cache_key = active.pop(future)
                        outcome = future.result()
                        pair_labels[pair] = outcome.label
                        records[pair]["decision"] = outcome.label
                        records[pair]["error"] = outcome.error
                        records[pair]["source"] = (
                            "llm_failure_fallback" if outcome.fallback else "llm"
                        )
                        records[pair]["decision_source"] = records[pair]["source"]
                        if outcome.fallback:
                            llm_failures += 1
                        else:
                            cache.put(
                                cache_key,
                                model=model,
                                entity_type=profiles_by_key[pair[0]].entity_type,
                                left_name=profiles_by_key[pair[0]].name,
                                right_name=profiles_by_key[pair[1]].name,
                                decision=outcome.label,
                            )
                            with _RUNTIME_LOCK:
                                _RUNTIME_DECISIONS[cache_key] = outcome.label
                        if outcome.pressure:
                            current_limit = max(pair_concurrency_min, current_limit - 1)
                            success_streak = 0
                            if outcome.cooldown > 0:
                                time.sleep(outcome.cooldown)
                        else:
                            success_streak += 1
                            if success_streak >= 32 and current_limit < pair_concurrency_max:
                                current_limit += 1
                                success_streak = 0

    deterministic_sources = {
        "human_approval",
        "trusted_registry_identity",
        "surface_equivalence",
        "explicit_textual_abbreviation",
        "same_paper_regular_plural",
    }
    pre_review: list[dict[str, Any]] = []
    same_adjacency: dict[str, set[str]] = {profile.key: set() for profile in profiles}
    for pair, label in pair_labels.items():
        if label != "SAME":
            continue
        record = records[pair]
        source = str(record.get("source") or "")
        deterministic = source in deterministic_sources
        reason = ""
        if not deterministic and not auto_apply_llm_only_same:
            reason = "llm_same_requires_review"
        elif (
            not deterministic
            and record.get("profile_similarity") is not None
            and record.get("name_similarity") is None
            and not profile_only_can_produce_same
        ):
            reason = "profile_only_same_forbidden"
        elif (
            not deterministic
            and name_channel_required_for_same
            and (
                record.get("name_similarity") is None
                or float(record.get("name_similarity") or 0.0) < same_name_similarity_min
            )
        ):
            reason = "name_channel_gate_failed"
        elif (
            not deterministic
            and record.get("profile_similarity") is not None
            and float(record.get("profile_similarity") or 0.0) < same_profile_similarity_min
        ):
            reason = "profile_similarity_gate_failed"
        elif (
            not deterministic
            and require_head_term_compatibility
            and not head_term_compatible(
            str(record.get("left") or ""), str(record.get("right") or "")
            )
        ):
            reason = "head_term_conflict"
        elif not deterministic and require_second_pass_contradiction_check:
            reason = second_pass_contradiction(
                str(record.get("left") or ""), str(record.get("right") or "")
            )
        record["auto_apply_eligible"] = not reason
        if reason:
            record["merge_conflict"] = reason
            pre_review.append({
                "reason": reason,
                "left_profile_key": pair[0],
                "right_profile_key": pair[1],
                "left": record.get("left"),
                "right": record.get("right"),
                "decision_source": source,
            })
            continue
        same_adjacency[pair[0]].add(pair[1])
        same_adjacency[pair[1]].add(pair[0])

    review_queue: list[dict[str, Any]] = list(pre_review)
    ambiguous: list[dict[str, Any]] = []
    visited: set[str] = set()
    for profile in profiles:
        if profile.key in visited or not same_adjacency[profile.key]:
            continue
        stack = [profile.key]
        component: set[str] = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(same_adjacency[current] - component)
        visited.update(component)
        stable_ids = {existing_ids[key] for key in component if existing_ids.get(key)}
        if len(component) > max_same_component_size:
            item = {
                "reason": "same_component_size_exceeded",
                "member_keys": sorted(component),
                "members": [profiles_by_key[key].name for key in sorted(component)],
                "component_size": len(component),
                "max_same_component_size": max_same_component_size,
            }
            review_queue.append(item)
            ambiguous.append(item)
            continue
        if len(stable_ids) > 1 and fail_on_multiple_existing_canonical_ids:
            item = {
                "reason": "multiple_existing_canonical_ids",
                "member_keys": sorted(component),
                "members": [profiles_by_key[key].name for key in sorted(component)],
                "canonical_ids": sorted(stable_ids),
            }
            review_queue.append(item)
            ambiguous.append(item)
            continue
        if len(stable_ids) == 1 and next(iter(stable_ids)) in existing_representatives:
            representative_key = existing_representatives[next(iter(stable_ids))]
            canonical = profiles_by_key[representative_key]
            component.add(representative_key)
        else:
            canonical = max(
                (profiles_by_key[key] for key in component),
                key=lambda item: _canonical_score(
                    item, existing_canonical_names, len(same_adjacency[item.key])
                ),
            )
        for member_key in sorted(component):
            if member_key == canonical.key:
                continue
            pair = tuple(sorted((canonical.key, member_key)))
            if pair_labels.get(pair) != "SAME":
                item = {
                    "reason": "missing_direct_same_to_canonical",
                    "canonical_profile_key": canonical.key,
                    "canonical": canonical.name,
                    "member_profile_key": member_key,
                    "member": profiles_by_key[member_key].name,
                }
                review_queue.append(item)
                ambiguous.append(item)
                continue
            canonical_by_profile[member_key] = canonical.key
            records[pair]["canonical_profile_key"] = canonical.key
            records[pair]["canonical"] = canonical.name
            records[pair]["member_profile_key"] = member_key
            records[pair]["member"] = profiles_by_key[member_key].name
            records[pair]["applied"] = True

    groups: dict[str, list[str]] = {}
    for profile in profiles:
        groups.setdefault(canonical_by_profile[profile.key], []).append(profile.key)
    for members in groups.values():
        members.sort(key=lambda key: profiles_by_key[key].name.casefold())

    alias_claims: dict[str, list[tuple[str, str, str]]] = {}
    for canonical_key, member_keys in groups.items():
        canonical_name = profiles_by_key[canonical_key].name
        for member_key in member_keys:
            member = profiles_by_key[member_key]
            for alias in member.aliases | {member.name}:
                alias_claims.setdefault(surface_key(alias), []).append(
                    (alias, canonical_name, member.entity_type)
                )

    alias_map: dict[str, str] = {}
    for normalized_alias, claims in sorted(alias_claims.items()):
        targets = {canonical for _, canonical, _ in claims}
        if len({target.casefold() for target in targets}) > 1:
            review_queue.append(
                {
                    "reason": "global_alias_target_conflict",
                    "normalized_alias": normalized_alias,
                    "aliases": sorted({alias for alias, _, _ in claims}, key=str.casefold),
                    "candidate_canonicals": sorted(targets, key=str.casefold),
                    "core_types": sorted({entity_type for _, _, entity_type in claims}),
                }
            )
            continue
        canonical_name = next(iter(targets))
        for alias, _, _ in claims:
            if alias != canonical_name:
                alias_map[alias] = canonical_name

    decisions = [records[pair] for pair in sorted(records)]
    for decision in decisions:
        if decision.get("decision") == "AMBIGUOUS":
            review_queue.append(dict(decision))
    return CanonicalizationResult(
        canonical_by_profile=canonical_by_profile,
        groups=groups,
        alias_map=dict(sorted(alias_map.items(), key=lambda item: item[0].casefold())),
        decisions=decisions,
        ambiguous_clusters=ambiguous,
        cache_hits=cache_hits,
        llm_failures=llm_failures,
        review_queue=review_queue,
        rule_resolved_count=rule_count,
        llm_reviewed_count=len(unresolved),
        llm_request_count=len(unresolved),
        final_concurrency=current_limit,
    )
