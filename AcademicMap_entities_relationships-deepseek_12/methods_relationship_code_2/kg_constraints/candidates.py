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
        raw_compact = re.sub(r"[^A-Za-z0-9]", "", short)
        letters = [character for character in raw_compact if character.isalpha()]
        compact = raw_compact.upper()
        if (
            len(compact) < 2
            or len(compact) > 12
            or not letters
            or not all(character.isupper() for character in letters)
        ):
            continue
        if acronym(long) != compact:
            continue
        if left.paper_ids & right.paper_ids:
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
        result = {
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


def _mean_similarity(keys: list[str], vectors: dict[str, list[float]]) -> float:
    values: list[float] = []
    for index, left in enumerate(keys):
        for right in keys[index + 1 :]:
            if left in vectors and right in vectors:
                values.append(cosine_similarity(vectors[left], vectors[right]))
    return sum(values) / len(values) if values else 0.0


def discover_candidate_clusters(
    profiles: list[EntityProfile],
    vectors: dict[str, list[float]],
    *,
    eps: float,
    min_samples: int,
    max_cluster_size: int,
) -> tuple[list[CandidateCluster], dict[str, Any]]:
    profiles_by_type: dict[str, list[EntityProfile]] = {}
    for profile in profiles:
        profiles_by_type.setdefault(profile.entity_type, []).append(profile)

    clusters: list[CandidateCluster] = []
    covered_pairs: set[tuple[str, str]] = set()
    dependency_error = ""
    try:
        from sklearn.cluster import DBSCAN
    except ImportError as exc:
        DBSCAN = None  # type: ignore[assignment]
        dependency_error = str(exc)

    if DBSCAN is not None:
        for entity_type, typed_profiles in sorted(profiles_by_type.items()):
            available = [profile for profile in typed_profiles if profile.key in vectors]
            if len(available) < min_samples:
                continue
            matrix = [vectors[profile.key] for profile in available]
            dimensions = {len(vector) for vector in matrix}
            if len(dimensions) != 1:
                raise ValueError(
                    f"Embedding dimensions differ within entity type {entity_type}: {sorted(dimensions)}"
                )
            labels = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(matrix)
            grouped: dict[int, list[str]] = {}
            for profile, label in zip(available, labels):
                if int(label) >= 0:
                    grouped.setdefault(int(label), []).append(profile.key)
            for label, keys in sorted(grouped.items()):
                ordered = sorted(keys)
                for index, left in enumerate(ordered):
                    for right in ordered[index + 1 :]:
                        covered_pairs.add((left, right))
                clusters.append(
                    CandidateCluster(
                        cluster_id=f"dbscan:{entity_type}:{label}",
                        entity_type=entity_type,
                        member_keys=tuple(ordered),
                        mean_similarity=_mean_similarity(ordered, vectors),
                        source="dbscan",
                        requires_manual_review=len(ordered) > max_cluster_size,
                    )
                )

    for index, left in enumerate(profiles):
        for right in profiles[index + 1 :]:
            pair = tuple(sorted((left.key, right.key)))
            if pair in covered_pairs or not explicit_abbreviation(left, right):
                continue
            clusters.append(
                CandidateCluster(
                    cluster_id=f"abbreviation:{pair[0][:10]}:{pair[1][:10]}",
                    entity_type=left.entity_type,
                    member_keys=pair,
                    mean_similarity=_mean_similarity(list(pair), vectors),
                    source="explicit_abbreviation",
                    requires_manual_review=False,
                )
            )

    clusters.sort(key=lambda cluster: (cluster.entity_type, cluster.cluster_id))
    report = {
        "cluster_count": len(clusters),
        "noise_entity_count": max(
            0,
            len(profiles) - len({key for cluster in clusters for key in cluster.member_keys}),
        ),
        "manual_review_cluster_count": sum(cluster.requires_manual_review for cluster in clusters),
        "dependency_error": dependency_error,
        "parameters": {
            "metric": "cosine",
            "eps": eps,
            "min_samples": min_samples,
            "max_cluster_size": max_cluster_size,
        },
    }
    return clusters, report


def _covered_pairs(clusters: list[CandidateCluster]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for cluster in clusters:
        ordered = sorted(cluster.member_keys)
        for index, left in enumerate(ordered):
            for right in ordered[index + 1 :]:
                pairs.add((left, right))
    return pairs


def augment_with_name_embedding_candidates(
    profiles: list[EntityProfile],
    profile_vectors: dict[str, list[float]],
    name_vectors: dict[str, list[float]],
    clusters: list[CandidateCluster],
    *,
    review_threshold: float,
    high_threshold: float,
) -> tuple[list[CandidateCluster], dict[str, Any]]:
    profiles_by_type: dict[str, list[EntityProfile]] = {}
    for profile in profiles:
        profiles_by_type.setdefault(profile.entity_type, []).append(profile)

    combined = list(clusters)
    profile_clusters = [cluster for cluster in clusters if cluster.source == "dbscan"]
    abbreviation_clusters = [
        cluster for cluster in clusters if cluster.source == "explicit_abbreviation"
    ]
    profile_pairs = _covered_pairs(profile_clusters)
    abbreviation_pairs = _covered_pairs(abbreviation_clusters)
    covered_pairs = _covered_pairs(clusters)
    name_pairs: list[dict[str, Any]] = []
    overlap_count = 0
    profile_overlap_count = 0
    abbreviation_overlap_count = 0
    added_count = 0
    high_count = 0
    review_count = 0

    for entity_type, typed_profiles in sorted(profiles_by_type.items()):
        available = sorted(
            (profile for profile in typed_profiles if profile.key in name_vectors),
            key=lambda profile: (profile.name.casefold(), profile.key),
        )
        dimensions = {len(name_vectors[profile.key]) for profile in available}
        if len(dimensions) > 1:
            raise ValueError(
                f"Name embedding dimensions differ within entity type "
                f"{entity_type}: {sorted(dimensions)}"
            )
        for index, left in enumerate(available):
            for right in available[index + 1 :]:
                name_similarity = cosine_similarity(
                    name_vectors[left.key], name_vectors[right.key]
                )
                if name_similarity < review_threshold:
                    continue
                pair = tuple(sorted((left.key, right.key)))
                route = (
                    "high_name_similarity"
                    if name_similarity > high_threshold
                    else "name_review"
                )
                if route == "high_name_similarity":
                    high_count += 1
                else:
                    review_count += 1
                profile_similarity = None
                if left.key in profile_vectors and right.key in profile_vectors:
                    profile_similarity = cosine_similarity(
                        profile_vectors[left.key], profile_vectors[right.key]
                    )
                already_covered = pair in covered_pairs
                name_pairs.append(
                    {
                        "entity_type": entity_type,
                        "left_key": pair[0],
                        "right_key": pair[1],
                        "left": left.name,
                        "right": right.name,
                        "name_similarity": round(name_similarity, 6),
                        "profile_similarity": (
                            round(profile_similarity, 6)
                            if profile_similarity is not None
                            else None
                        ),
                        "name_route": route,
                        "source": "name_embedding",
                        "already_covered": already_covered,
                        "added": not already_covered,
                    }
                )
                if already_covered:
                    overlap_count += 1
                    if pair in profile_pairs:
                        profile_overlap_count += 1
                    if pair in abbreviation_pairs:
                        abbreviation_overlap_count += 1
                    continue
                combined.append(
                    CandidateCluster(
                        cluster_id=(
                            f"name_embedding:{entity_type}:"
                            f"{pair[0][:10]}:{pair[1][:10]}"
                        ),
                        entity_type=entity_type,
                        member_keys=pair,
                        mean_similarity=(
                            profile_similarity if profile_similarity is not None else 0.0
                        ),
                        source="name_embedding",
                        requires_manual_review=False,
                        name_similarity=name_similarity,
                        profile_similarity=profile_similarity,
                        name_route=route,
                    )
                )
                covered_pairs.add(pair)
                added_count += 1

    return combined, {
        "profile_cluster_count": len(profile_clusters),
        "profile_candidate_pair_count": len(profile_pairs),
        "explicit_abbreviation_pair_count": len(abbreviation_pairs),
        "preexisting_candidate_pair_count": len(_covered_pairs(clusters)),
        "name_candidate_pair_count": len(name_pairs),
        "overlap_pair_count": overlap_count,
        "profile_overlap_pair_count": profile_overlap_count,
        "abbreviation_overlap_pair_count": abbreviation_overlap_count,
        "name_only_added_pair_count": added_count,
        "unique_candidate_pair_count": len(covered_pairs),
        "high_name_similarity_count": high_count,
        "name_review_count": review_count,
        "thresholds": {
            "review": review_threshold,
            "high": high_threshold,
        },
        "name_pairs": name_pairs,
    }


def _topk_channel_pairs(
    profiles: list[EntityProfile],
    vectors: dict[str, list[float]],
    *,
    top_k: int,
    min_similarity: float,
) -> dict[tuple[str, str], float]:
    pairs: dict[tuple[str, str], float] = {}
    profiles_by_type: dict[str, list[EntityProfile]] = {}
    for profile in profiles:
        if profile.key in vectors:
            profiles_by_type.setdefault(profile.entity_type, []).append(profile)
    for entity_type, typed_profiles in sorted(profiles_by_type.items()):
        ordered = sorted(
            typed_profiles, key=lambda profile: (profile.name.casefold(), profile.key)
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
            for score, _, right_key in ranked[:top_k]:
                pair = tuple(sorted((left.key, right_key)))
                pairs[pair] = max(score, pairs.get(pair, -1.0))
    return pairs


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
) -> tuple[list[CandidateCluster], dict[str, Any]]:
    profiles_by_key = {profile.key: profile for profile in profiles}
    name_pairs = _topk_channel_pairs(
        profiles,
        name_vectors,
        top_k=name_top_k,
        min_similarity=name_min_similarity,
    )
    profile_pairs = _topk_channel_pairs(
        profiles,
        profile_vectors,
        top_k=profile_top_k,
        min_similarity=profile_min_similarity,
    )
    pair_sources: dict[tuple[str, str], set[str]] = {}
    for pair in name_pairs:
        pair_sources.setdefault(pair, set()).add("name_topk")
    for pair in profile_pairs:
        pair_sources.setdefault(pair, set()).add("profile_topk")

    abbreviation_count = 0
    for index, left in enumerate(profiles):
        for right in profiles[index + 1 :]:
            if not explicit_abbreviation(left, right):
                continue
            pair = tuple(sorted((left.key, right.key)))
            if "explicit_abbreviation" not in pair_sources.setdefault(pair, set()):
                abbreviation_count += 1
            pair_sources[pair].add("explicit_abbreviation")

    for raw_pair, source in (forced_pairs or {}).items():
        pair = tuple(sorted(raw_pair))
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
        left = profiles_by_key[pair[0]]
        right = profiles_by_key[pair[1]]
        name_similarity = name_pairs.get(pair)
        profile_similarity = profile_pairs.get(pair)
        sources = sorted(pair_sources[pair])
        source = "+".join(sources)
        clusters.append(
            CandidateCluster(
                cluster_id=f"topk:{left.entity_type}:{index:06d}",
                entity_type=left.entity_type,
                member_keys=pair,
                mean_similarity=(
                    profile_similarity
                    if profile_similarity is not None
                    else (name_similarity or 0.0)
                ),
                source=source,
                requires_manual_review=False,
                name_similarity=name_similarity,
                profile_similarity=profile_similarity,
                name_route="topk" if name_similarity is not None else "",
            )
        )
        pair_audit.append(
            {
                "left_key": pair[0],
                "right_key": pair[1],
                "left": left.name,
                "right": right.name,
                "entity_type": left.entity_type,
                "sources": sources,
                "name_similarity": (
                    round(name_similarity, 6) if name_similarity is not None else None
                ),
                "profile_similarity": (
                    round(profile_similarity, 6)
                    if profile_similarity is not None
                    else None
                ),
            }
        )
    return clusters, {
        "strategy": "topk",
        "candidate_pair_count": len(clusters),
        "name_candidate_pair_count": len(name_pairs),
        "profile_candidate_pair_count": len(profile_pairs),
        "overlap_pair_count": len(set(name_pairs) & set(profile_pairs)),
        "explicit_abbreviation_pair_count": abbreviation_count,
        "forced_pair_count": sum(bool(set(sources) - {"name_topk", "profile_topk", "explicit_abbreviation"}) for sources in pair_sources.values()),
        "parameters": {
            "name_top_k": name_top_k,
            "profile_top_k": profile_top_k,
            "name_min_similarity": name_min_similarity,
            "profile_min_similarity": profile_min_similarity,
        },
        "pairs": pair_audit,
    }
