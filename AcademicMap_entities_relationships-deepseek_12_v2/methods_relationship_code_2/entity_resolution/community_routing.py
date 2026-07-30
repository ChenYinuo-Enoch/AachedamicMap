from __future__ import annotations

from collections import defaultdict
from typing import Any

from .profiles import EntityProfile
from .validation import surface_key


def build_community_routes(
    profiles: list[EntityProfile],
    delta_progress: dict[str, Any],
    *,
    query_keys: set[str],
    identity_info: dict[str, dict[str, str]],
    membership: dict[str, str],
    top_n: int,
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Route unresolved query profiles using distinct, already-resolved neighbors."""
    profiles_by_key = {profile.key: profile for profile in profiles}
    exact: dict[tuple[str, str], str] = {}
    loose: dict[str, list[str]] = defaultdict(list)
    for profile in profiles:
        exact[(surface_key(profile.name), profile.entity_type)] = profile.key
        loose[surface_key(profile.name)].append(profile.key)

    def endpoint_key(name: Any, entity_type: Any) -> str:
        normalized = surface_key(str(name or ""))
        typed = exact.get((normalized, str(entity_type or "")))
        if typed:
            return typed
        candidates = loose.get(normalized, [])
        return candidates[0] if len(candidates) == 1 else ""

    anchors_by_query: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for relation in delta_progress.get("all_structured_relationships") or []:
        if not isinstance(relation, dict):
            continue
        source_key = endpoint_key(relation.get("source"), relation.get("source_type"))
        target_key = endpoint_key(relation.get("target"), relation.get("target_type"))
        for query_key, neighbor_key in ((source_key, target_key), (target_key, source_key)):
            if query_key not in query_keys or not neighbor_key:
                continue
            neighbor_id = str((identity_info.get(neighbor_key) or {}).get("canonical_id") or "")
            community_id = str(membership.get(neighbor_id) or "")
            if neighbor_id and community_id:
                anchors_by_query[query_key][community_id].add(neighbor_id)

    selected_by_query: dict[str, list[str]] = {}
    route_items: list[dict[str, Any]] = []
    for query_key in sorted(query_keys):
        query = profiles_by_key[query_key]
        identity = identity_info.get(query_key) or {}
        inherited_id = str(identity.get("canonical_id") or "")
        inherited_community = str(membership.get(inherited_id) or "")
        if inherited_id:
            selected = [inherited_community] if inherited_community else []
            resolution = "registry_identity"
        else:
            ranked = sorted(
                anchors_by_query.get(query_key, {}).items(),
                key=lambda item: (-len(item[1]), item[0]),
            )
            selected = [community_id for community_id, _ in ranked[:top_n]]
            resolution = "community_vote" if selected else "global_required"
        selected_by_query[query_key] = selected
        route_items.append(
            {
                "profile_key": query_key,
                "name": query.name,
                "core_type": query.entity_type,
                "resolution": resolution,
                "inherited_canonical_id": inherited_id,
                "selected_communities": selected,
                "community_scores": [
                    {
                        "community_id": community_id,
                        "votes": len(anchor_ids),
                        "anchor_entity_ids": sorted(anchor_ids),
                    }
                    for community_id, anchor_ids in sorted(
                        anchors_by_query.get(query_key, {}).items(),
                        key=lambda item: (-len(item[1]), item[0]),
                    )
                ],
                "candidate_pool_size": 0,
            }
        )

    candidate_keys_by_query: dict[str, set[str]] = {}
    route_by_key = {
        str(item.get("profile_key") or ""): item for item in route_items
    }
    for query_key in sorted(query_keys):
        query = profiles_by_key[query_key]
        selected = set(selected_by_query.get(query_key) or [])
        allowed: set[str] = set()
        if selected:
            for profile in profiles:
                if profile.key == query_key or profile.entity_type != query.entity_type:
                    continue
                if profile.key in query_keys:
                    if selected & set(selected_by_query.get(profile.key) or []):
                        allowed.add(profile.key)
                    continue
                canonical_id = str(
                    (identity_info.get(profile.key) or {}).get("canonical_id") or ""
                )
                if str(membership.get(canonical_id) or "") in selected:
                    allowed.add(profile.key)
        candidate_keys_by_query[query_key] = allowed
        route_by_key[query_key]["candidate_pool_size"] = len(allowed)

    return candidate_keys_by_query, {
        "query_profile_count": len(query_keys),
        "registry_identity_count": sum(
            item["resolution"] == "registry_identity" for item in route_items
        ),
        "community_routed_count": sum(
            item["resolution"] == "community_vote" for item in route_items
        ),
        "community_route_rate": round(
            sum(item["resolution"] == "community_vote" for item in route_items)
            / len(query_keys),
            6,
        ) if query_keys else 0.0,
        "global_required_count": sum(
            item["resolution"] == "global_required" for item in route_items
        ),
        "routes": route_items,
    }


def community_subset_profiles(
    profiles: list[EntityProfile],
    query_keys: set[str],
    candidate_keys_by_query: dict[str, set[str]],
) -> list[EntityProfile]:
    allowed = set(query_keys)
    for keys in candidate_keys_by_query.values():
        allowed.update(keys)
    return [profile for profile in profiles if profile.key in allowed]
