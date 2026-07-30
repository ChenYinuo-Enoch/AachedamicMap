from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from .profiles import EntityProfile
from .validation import surface_key


class LeidenUnavailable(RuntimeError):
    pass


@dataclass
class CommunityResult:
    membership: dict[str, str]
    communities: list[dict[str, Any]]
    dependency_error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "membership": dict(self.membership),
            "communities": list(self.communities),
            "dependency_error": self.dependency_error,
        }


def preflight_community_dependencies(
    *, pipeline_profile: str, global_fallback_enabled: bool
) -> None:
    if pipeline_profile != "full" or global_fallback_enabled:
        return
    try:
        import igraph  # noqa: F401
        import leidenalg  # noqa: F401
    except ImportError as exc:
        raise LeidenUnavailable(
            "Full profile requires python-igraph and leidenalg. "
            "Install the community dependency group or explicitly enable global fallback."
        ) from exc


def _load_leiden(mode: str):
    try:
        import igraph
        import leidenalg

        return igraph, leidenalg, ""
    except ImportError as exc:
        message = f"Leiden dependencies unavailable: {exc}"
        if mode == "enforce":
            raise LeidenUnavailable(message) from exc
        return None, None, message


def _partition(
    node_ids: list[str],
    weighted_edges: Counter[tuple[str, str]],
    *,
    seed: int,
    mode: str,
) -> tuple[list[set[str]], str]:
    igraph, leidenalg, error = _load_leiden(mode)
    if error:
        return [], error
    if not node_ids:
        return [], ""
    index = {node_id: position for position, node_id in enumerate(node_ids)}
    edges = [
        (index[left], index[right])
        for left, right in weighted_edges
        if left in index and right in index and left != right
    ]
    weights = [
        float(weighted_edges[(left, right)])
        for left, right in weighted_edges
        if left in index and right in index and left != right
    ]
    if not edges:
        return [{node_id} for node_id in node_ids], ""
    graph = igraph.Graph(n=len(node_ids), edges=edges, directed=False)
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights,
        seed=seed,
    )
    communities = [
        {node_ids[int(position)] for position in members}
        for members in partition
    ]
    covered = set().union(*communities) if communities else set()
    communities.extend({node_id} for node_id in node_ids if node_id not in covered)
    return communities, ""


def _temporary_ids(communities: list[set[str]]) -> CommunityResult:
    ordered = sorted(communities, key=lambda members: sorted(members)[0] if members else "")
    membership: dict[str, str] = {}
    payload: list[dict[str, Any]] = []
    for index, members in enumerate(ordered, start=1):
        community_id = f"candidate-community-{index:04d}"
        sorted_members = sorted(members)
        for member in sorted_members:
            membership[member] = community_id
        payload.append(
            {
                "community_id": community_id,
                "members": sorted_members,
                "size": len(sorted_members),
            }
        )
    return CommunityResult(membership=membership, communities=payload)


def detect_profile_communities(
    profiles: list[EntityProfile],
    relationships: list[dict[str, Any]],
    *,
    seed: int,
    mode: str,
) -> CommunityResult:
    lookup: dict[tuple[str, str], str] = {}
    loose_lookup: dict[str, list[str]] = defaultdict(list)
    for profile in profiles:
        lookup[(surface_key(profile.name), profile.entity_type)] = profile.key
        loose_lookup[surface_key(profile.name)].append(profile.key)

    edges: Counter[tuple[str, str]] = Counter()
    for relation in relationships:
        source_key = lookup.get(
            (surface_key(str(relation.get("source") or "")), str(relation.get("source_type") or ""))
        )
        target_key = lookup.get(
            (surface_key(str(relation.get("target") or "")), str(relation.get("target_type") or ""))
        )
        if source_key is None:
            candidates = loose_lookup.get(surface_key(str(relation.get("source") or "")), [])
            source_key = candidates[0] if len(candidates) == 1 else None
        if target_key is None:
            candidates = loose_lookup.get(surface_key(str(relation.get("target") or "")), [])
            target_key = candidates[0] if len(candidates) == 1 else None
        if source_key and target_key and source_key != target_key:
            edges[tuple(sorted((source_key, target_key)))] += 1

    communities, error = _partition(
        [profile.key for profile in profiles],
        edges,
        seed=seed,
        mode=mode,
    )
    if error:
        return CommunityResult(membership={}, communities=[], dependency_error=error)
    return _temporary_ids(communities)


def _previous_sets(previous: Any) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    if isinstance(previous, dict):
        previous = previous.get("communities") or []
    if not isinstance(previous, list):
        return result
    for item in previous:
        if not isinstance(item, dict):
            continue
        community_id = str(item.get("community_id") or "")
        members = {str(value) for value in item.get("members") or [] if str(value)}
        if community_id and members:
            result[community_id] = members
    return result


def _align_ids(
    communities: list[set[str]],
    previous: Any,
    min_jaccard: float,
) -> list[tuple[str, set[str], float]]:
    old = _previous_sets(previous)
    used: set[str] = set()
    aligned: list[tuple[str, set[str], float]] = []
    for members in sorted(communities, key=lambda value: sorted(value)[0] if value else ""):
        best_id = ""
        best_score = 0.0
        for community_id, old_members in old.items():
            if community_id in used:
                continue
            union = members | old_members
            score = len(members & old_members) / len(union) if union else 0.0
            if score > best_score or (score == best_score and community_id < best_id):
                best_id = community_id
                best_score = score
        if not best_id or best_score < min_jaccard:
            digest = hashlib.sha256("\0".join(sorted(members)).encode("utf-8")).hexdigest()[:16]
            best_id = f"community:{digest}"
            best_score = 0.0
        used.add(best_id)
        aligned.append((best_id, members, best_score))
    return aligned


def detect_final_communities(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    *,
    previous: Any,
    seed: int,
    min_jaccard: float,
    mode: str,
) -> CommunityResult:
    node_ids = sorted(
        {str(entity.get("id") or "") for entity in entities if str(entity.get("id") or "")}
    )
    edges: Counter[tuple[str, str]] = Counter()
    for relation in relationships:
        source = str(relation.get("source_id") or "")
        target = str(relation.get("target_id") or "")
        if source and target and source != target:
            edges[tuple(sorted((source, target)))] += max(1, int(relation.get("count") or 1))
    communities, error = _partition(node_ids, edges, seed=seed, mode=mode)
    if error:
        return CommunityResult(membership={}, communities=[], dependency_error=error)

    membership: dict[str, str] = {}
    payload: list[dict[str, Any]] = []
    for community_id, members, score in _align_ids(
        communities, previous, min_jaccard
    ):
        ordered = sorted(members)
        for member in ordered:
            membership[member] = community_id
        payload.append(
            {
                "community_id": community_id,
                "members": ordered,
                "size": len(ordered),
                "previous_jaccard": round(score, 6),
            }
        )
    payload.sort(key=lambda item: item["community_id"])
    return CommunityResult(membership=membership, communities=payload)
