from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from .profiles import EntityProfile


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def acronym(value: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", str(value or ""))
    if len(words) < 2:
        return ""
    return "".join(word[0] for word in words if word).upper()


def explicit_abbreviation(left: EntityProfile, right: EntityProfile) -> bool:
    if left.entity_type != right.entity_type:
        return False
    for short, long in ((left.name, right.name), (right.name, left.name)):
        compact = re.sub(r"[^A-Za-z0-9]", "", short)
        letters = [character for character in compact if character.isalpha()]
        if not 2 <= len(compact) <= 12 or not letters:
            continue
        if not all(character.isupper() for character in letters):
            continue
        if acronym(long) == compact.upper() and left.paper_ids & right.paper_ids:
            return True
    return False


@dataclass(frozen=True)
class CandidateCluster:
    cluster_id: str
    entity_type: str
    member_keys: tuple[str, ...]
    mean_similarity: float
    source: str
    requires_manual_review: bool
    name_similarity: float | None = None
    profile_similarity: float | None = None
    name_route: str = ""

    def as_dict(self, profiles_by_key: dict[str, EntityProfile]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "cluster_id": self.cluster_id,
            "entity_type": self.entity_type,
            "members": [profiles_by_key[key].name for key in self.member_keys],
            "member_keys": list(self.member_keys),
            "mean_similarity": round(self.mean_similarity, 6),
            "source": self.source,
            "requires_manual_review": self.requires_manual_review,
        }
        if self.name_similarity is not None:
            result["name_similarity"] = round(self.name_similarity, 6)
        if self.profile_similarity is not None:
            result["profile_similarity"] = round(self.profile_similarity, 6)
        if self.name_route:
            result["name_route"] = self.name_route
        return result


def _pairs_from_neighbors(
    neighbors: dict[str, list[dict[str, Any]]],
    *,
    query_keys: set[str] | None = None,
    mutual_required: bool,
) -> dict[tuple[str, str], float]:
    directed = {
        (left, str(item.get("key") or "")): float(item.get("score") or 0.0)
        for left, values in neighbors.items()
        for item in values
        if str(item.get("key") or "") and str(item.get("key") or "") != left
    }
    pairs: dict[tuple[str, str], float] = {}
    for (left, right), score in directed.items():
        if query_keys is not None and left not in query_keys and right not in query_keys:
            continue
        if mutual_required and (right, left) not in directed:
            continue
        pair = tuple(sorted((left, right)))
        pairs[pair] = max(score, directed.get((right, left), -1.0), pairs.get(pair, -1.0))
    return pairs


def _topk_channel_pairs(
    profiles: list[EntityProfile],
    vectors: dict[str, list[float]],
    *,
    top_k: int,
    min_similarity: float,
    mutual_required: bool = False,
    neighbor_sink: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[tuple[str, str], float]:
    neighbors = neighbor_sink if neighbor_sink is not None else {}
    profiles_by_type: dict[str, list[EntityProfile]] = {}
    for profile in profiles:
        if profile.key in vectors:
            profiles_by_type.setdefault(profile.entity_type, []).append(profile)

    for entity_type, typed_profiles in sorted(profiles_by_type.items()):
        ordered = sorted(
            typed_profiles,
            key=lambda profile: (profile.name.casefold(), profile.key),
        )
        dimensions = {len(vectors[profile.key]) for profile in ordered}
        if len(dimensions) > 1:
            raise ValueError(
                f"Embedding dimensions differ within entity type "
                f"{entity_type}: {sorted(dimensions)}"
            )
        for left in ordered:
            ranked: list[tuple[float, str, str]] = []
            for right in ordered:
                if left.key == right.key:
                    continue
                score = cosine_similarity(vectors[left.key], vectors[right.key])
                if score >= min_similarity:
                    ranked.append((score, right.name.casefold(), right.key))
            ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
            neighbors[left.key] = [
                {"key": right_key, "score": round(score, 12)}
                for score, _, right_key in ranked[:top_k]
            ]
    return _pairs_from_neighbors(neighbors, mutual_required=mutual_required)

def _load_neighbor_map(
    raw: dict[str, Any] | None,
    valid_keys: set[str],
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for key, values in (raw or {}).items():
        if key not in valid_keys or not isinstance(values, list):
            continue
        cleaned = [
            {"key": str(item.get("key") or ""), "score": float(item.get("score") or 0.0)}
            for item in values
            if isinstance(item, dict)
            and str(item.get("key") or "") in valid_keys
            and str(item.get("key") or "") != key
        ]
        result[key] = cleaned
    return result


def _incremental_channel_pairs(
    profiles: list[EntityProfile],
    vectors: dict[str, list[float]],
    *,
    query_keys: set[str],
    top_k: int,
    min_similarity: float,
    previous_neighbors: dict[str, Any] | None,
    mutual_required: bool = False,
) -> tuple[dict[tuple[str, str], float], dict[str, list[dict[str, Any]]]]:
    profiles_by_key = {profile.key: profile for profile in profiles if profile.key in vectors}
    valid_keys = set(profiles_by_key)
    queries = query_keys & valid_keys
    if not previous_neighbors:
        neighbors: dict[str, list[dict[str, Any]]] = {}
        _topk_channel_pairs(
            list(profiles_by_key.values()),
            vectors,
            top_k=top_k,
            min_similarity=min_similarity,
            neighbor_sink=neighbors,
        )
    else:
        neighbors = _load_neighbor_map(previous_neighbors, valid_keys)
        # Drop stale query entries once, then rebuild all query-to-old reverse
        # neighbors together. Doing this inside the query loop would erase the
        # reverse candidates added for earlier queries in the same delta.
        for candidate_key, values in list(neighbors.items()):
            neighbors[candidate_key] = [
                item
                for item in values
                if str(item.get("key") or "") not in queries
            ]
        by_type: dict[str, list[EntityProfile]] = {}
        for profile in profiles_by_key.values():
            by_type.setdefault(profile.entity_type, []).append(profile)
        for query_key in sorted(queries):
            query = profiles_by_key[query_key]
            ranked: list[tuple[float, str, str]] = []
            for candidate in by_type.get(query.entity_type, []):
                if candidate.key == query_key:
                    continue
                score = cosine_similarity(vectors[query_key], vectors[candidate.key])
                if score < min_similarity:
                    continue
                ranked.append((score, candidate.name.casefold(), candidate.key))

                reverse = {
                    str(item.get("key") or ""): float(item.get("score") or 0.0)
                    for item in neighbors.get(candidate.key, [])
                }
                reverse[query_key] = max(score, reverse.get(query_key, -1.0))
                reverse_ranked = sorted(
                    reverse.items(),
                    key=lambda item: (
                        -item[1],
                        profiles_by_key[item[0]].name.casefold(),
                        item[0],
                    ),
                )[:top_k]
                neighbors[candidate.key] = [
                    {"key": key, "score": round(value, 12)}
                    for key, value in reverse_ranked
                ]
            ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
            neighbors[query_key] = [
                {"key": key, "score": round(score, 12)}
                for score, _, key in ranked[:top_k]
            ]

    pairs = _pairs_from_neighbors(
        neighbors,
        query_keys=queries,
        mutual_required=mutual_required,
    )
    return pairs, neighbors


def _assemble_candidates(
    profiles: list[EntityProfile],
    name_pairs: dict[tuple[str, str], float],
    profile_pairs: dict[tuple[str, str], float],
    *,
    forced_pairs: dict[tuple[str, str], str] | None,
    query_keys: set[str] | None = None,
    source_prefix: str = "",
) -> tuple[list[CandidateCluster], dict[str, Any]]:
    profiles_by_key = {profile.key: profile for profile in profiles}
    pair_sources: dict[tuple[str, str], set[str]] = {}
    name_source = f"{source_prefix}name_topk"
    profile_source = f"{source_prefix}profile_topk"
    for pair in name_pairs:
        pair_sources.setdefault(pair, set()).add(name_source)
    for pair in profile_pairs:
        pair_sources.setdefault(pair, set()).add(profile_source)

    abbreviation_count = 0
    for index, left in enumerate(profiles):
        for right in profiles[index + 1 :]:
            if query_keys is not None and left.key not in query_keys and right.key not in query_keys:
                continue
            if not explicit_abbreviation(left, right):
                continue
            pair = tuple(sorted((left.key, right.key)))
            sources = pair_sources.setdefault(pair, set())
            if "explicit_abbreviation" not in sources:
                abbreviation_count += 1
            sources.add("explicit_abbreviation")

    for raw_pair, source in (forced_pairs or {}).items():
        pair = tuple(sorted(raw_pair))
        if query_keys is not None and pair[0] not in query_keys and pair[1] not in query_keys:
            continue
        if pair[0] == pair[1] or pair[0] not in profiles_by_key or pair[1] not in profiles_by_key:
            continue
        if profiles_by_key[pair[0]].entity_type != profiles_by_key[pair[1]].entity_type:
            continue
        pair_sources.setdefault(pair, set()).update(
            value for value in str(source).split("+") if value
        )

    clusters: list[CandidateCluster] = []
    pair_audit: list[dict[str, Any]] = []
    for index, pair in enumerate(sorted(pair_sources)):
        left, right = profiles_by_key[pair[0]], profiles_by_key[pair[1]]
        name_similarity = name_pairs.get(pair)
        profile_similarity = profile_pairs.get(pair)
        sources = sorted(pair_sources[pair])
        clusters.append(CandidateCluster(
            cluster_id=f"topk:{left.entity_type}:{index:06d}",
            entity_type=left.entity_type,
            member_keys=pair,
            mean_similarity=profile_similarity if profile_similarity is not None else (name_similarity or 0.0),
            source="+".join(sources),
            requires_manual_review=False,
            name_similarity=name_similarity,
            profile_similarity=profile_similarity,
            name_route="topk" if name_similarity is not None else "",
        ))
        pair_audit.append({
            "left_key": pair[0], "right_key": pair[1],
            "left": left.name, "right": right.name,
            "entity_type": left.entity_type, "sources": sources,
            "name_similarity": round(name_similarity, 6) if name_similarity is not None else None,
            "profile_similarity": round(profile_similarity, 6) if profile_similarity is not None else None,
        })
    return clusters, {
        "candidate_pair_count": len(clusters),
        "raw_candidate_pair_count": len(name_pairs) + len(profile_pairs)
        + abbreviation_count + len(forced_pairs or {}),
        "deduplicated_pair_count": len(clusters),
        "name_candidate_pair_count": len(name_pairs),
        "profile_candidate_pair_count": len(profile_pairs),
        "overlap_pair_count": len(set(name_pairs) & set(profile_pairs)),
        "explicit_abbreviation_pair_count": abbreviation_count,
        "pairs": pair_audit,
    }


def discover_topk_candidates(
    profiles: list[EntityProfile],
    profile_vectors: dict[str, list[float]],
    name_vectors: dict[str, list[float]],
    *,
    name_top_k: int,
    profile_top_k: int,
    name_min_similarity: float,
    profile_min_similarity: float,
    forced_pairs: dict[tuple[str, str], str] | None = None,
    mutual_top_k_required: bool = False,
) -> tuple[list[CandidateCluster], dict[str, Any]]:
    name_neighbors: dict[str, list[dict[str, Any]]] = {}
    profile_neighbors: dict[str, list[dict[str, Any]]] = {}
    name_pairs = _topk_channel_pairs(
        profiles,
        name_vectors,
        top_k=name_top_k,
        min_similarity=name_min_similarity,
        mutual_required=mutual_top_k_required,
        neighbor_sink=name_neighbors,
    )
    profile_pairs = _topk_channel_pairs(
        profiles,
        profile_vectors,
        top_k=profile_top_k,
        min_similarity=profile_min_similarity,
        mutual_required=mutual_top_k_required,
        neighbor_sink=profile_neighbors,
    )
    clusters, report = _assemble_candidates(
        profiles,
        name_pairs,
        profile_pairs,
        forced_pairs=forced_pairs,
    )
    one_way_name_pairs = _pairs_from_neighbors(name_neighbors, mutual_required=False)
    one_way_profile_pairs = _pairs_from_neighbors(profile_neighbors, mutual_required=False)
    one_way_pairs = set(one_way_name_pairs) | set(one_way_profile_pairs)
    mutual_pairs = set(name_pairs) | set(profile_pairs)
    report.update({
        "strategy": "topk",
        "one_way_candidate_count": len(one_way_pairs),
        "mutual_candidate_count": len(mutual_pairs),
        "mutual_candidate_reduction_rate": round(
            1.0 - (len(mutual_pairs) / len(one_way_pairs)), 6
        ) if one_way_pairs else 0.0,
        "mutual_top_k_required": mutual_top_k_required,
        "parameters": {
            "name_top_k": name_top_k,
            "profile_top_k": profile_top_k,
            "name_min_similarity": name_min_similarity,
            "profile_min_similarity": profile_min_similarity,
        },
        "_retrieval_index": {
            "name": name_neighbors,
            "profile": profile_neighbors,
        },
    })
    standard_sources = {"name_topk", "profile_topk", "explicit_abbreviation"}
    report["forced_pair_count"] = sum(
        bool(set(item["sources"]) - standard_sources) for item in report["pairs"]
    )
    return clusters, report


def discover_incremental_topk_candidates(
    profiles: list[EntityProfile],
    profile_vectors: dict[str, list[float]],
    name_vectors: dict[str, list[float]],
    *,
    query_keys: set[str],
    name_top_k: int,
    profile_top_k: int,
    name_min_similarity: float,
    profile_min_similarity: float,
    forced_pairs: dict[tuple[str, str], str] | None = None,
    previous_index: dict[str, Any] | None = None,
    source_prefix: str = "global_",
    mutual_top_k_required: bool = False,
) -> tuple[list[CandidateCluster], dict[str, Any], dict[str, Any]]:
    previous = previous_index or {}
    name_pairs, name_neighbors = _incremental_channel_pairs(
        profiles,
        name_vectors,
        query_keys=query_keys,
        top_k=name_top_k,
        min_similarity=name_min_similarity,
        previous_neighbors=previous.get("name") if isinstance(previous, dict) else None,
        mutual_required=mutual_top_k_required,
    )
    profile_pairs, profile_neighbors = _incremental_channel_pairs(
        profiles,
        profile_vectors,
        query_keys=query_keys,
        top_k=profile_top_k,
        min_similarity=profile_min_similarity,
        previous_neighbors=previous.get("profile") if isinstance(previous, dict) else None,
        mutual_required=mutual_top_k_required,
    )
    clusters, report = _assemble_candidates(
        profiles,
        name_pairs,
        profile_pairs,
        forced_pairs=forced_pairs,
        query_keys=query_keys,
        source_prefix=source_prefix,
    )
    one_way_name_pairs = _pairs_from_neighbors(
        name_neighbors, query_keys=query_keys, mutual_required=False
    )
    one_way_profile_pairs = _pairs_from_neighbors(
        profile_neighbors, query_keys=query_keys, mutual_required=False
    )
    one_way_pairs = set(one_way_name_pairs) | set(one_way_profile_pairs)
    mutual_pairs = set(name_pairs) | set(profile_pairs)
    report.update({
        "strategy": "incremental_topk",
        "one_way_candidate_count": len(one_way_pairs),
        "mutual_candidate_count": len(mutual_pairs),
        "mutual_candidate_reduction_rate": round(
            1.0 - (len(mutual_pairs) / len(one_way_pairs)), 6
        ) if one_way_pairs else 0.0,
        "mutual_top_k_required": mutual_top_k_required,
        "query_profile_count": len(query_keys),
        "parameters": {
            "name_top_k": name_top_k,
            "profile_top_k": profile_top_k,
            "name_min_similarity": name_min_similarity,
            "profile_min_similarity": profile_min_similarity,
        },
    })
    return clusters, report, {"name": name_neighbors, "profile": profile_neighbors}
