from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .community import CommunityResult


def build_structure_audit(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    communities: CommunityResult,
    *,
    previous: Any = None,
) -> dict[str, Any]:
    degree: Counter[str] = Counter()
    cross_community_edges: list[dict[str, Any]] = []
    for relation in relationships:
        source_id = str(relation.get("source_id") or "")
        target_id = str(relation.get("target_id") or "")
        if not source_id or not target_id:
            continue
        weight = max(1, int(relation.get("count") or 1))
        degree[source_id] += weight
        degree[target_id] += weight
        source_community = communities.membership.get(source_id, "")
        target_community = communities.membership.get(target_id, "")
        if (
            source_community
            and target_community
            and source_community != target_community
        ):
            cross_community_edges.append(
                {
                    "relationship_id": relation.get("id"),
                    "source_id": source_id,
                    "source": relation.get("source"),
                    "target_id": target_id,
                    "target": relation.get("target"),
                    "relation": relation.get("relation"),
                    "source_community": source_community,
                    "target_community": target_community,
                    "weight": weight,
                }
            )

    values = [degree[str(entity.get("id") or "")] for entity in entities]
    mean = sum(values) / len(values) if values else 0.0
    variance = (
        sum((value - mean) ** 2 for value in values) / len(values)
        if values
        else 0.0
    )
    threshold = max(10, math.ceil(mean + 3 * math.sqrt(variance)))
    supernodes = [
        {
            "entity_id": str(entity.get("id") or ""),
            "entity": entity.get("name"),
            "entity_type": entity.get("type") or entity.get("core_type"),
            "weighted_degree": degree[str(entity.get("id") or "")],
            "threshold": threshold,
        }
        for entity in entities
        if degree[str(entity.get("id") or "")] > threshold
    ]
    supernodes.sort(key=lambda item: (-item["weighted_degree"], str(item["entity"])))
    cross_community_edges.sort(
        key=lambda item: (-item["weight"], str(item["source"]), str(item["target"]))
    )

    previous_exists = bool(
        isinstance(previous, dict) and (previous.get("communities") or previous.get("membership"))
    )
    community_changes = [
        {
            "community_id": item.get("community_id"),
            "size": item.get("size"),
            "previous_jaccard": float(item.get("previous_jaccard") or 0.0),
            "members": list(item.get("members") or []),
        }
        for item in communities.communities
        if previous_exists and float(item.get("previous_jaccard") or 0.0) < 0.50
    ]
    warnings: list[str] = []
    if communities.dependency_error:
        warnings.append(communities.dependency_error)
    if supernodes:
        warnings.append(f"Detected {len(supernodes)} unusually high-degree entities")
    if community_changes:
        warnings.append(f"Detected {len(community_changes)} communities with low release alignment")

    return {
        "audit_only": True,
        "changes_graph": False,
        "dependency_error": communities.dependency_error,
        "community_count": len(communities.communities),
        "supernode_threshold": threshold,
        "supernodes": supernodes,
        "cross_community_bridge_count": len(cross_community_edges),
        "cross_community_bridges": cross_community_edges,
        "community_change_count": len(community_changes),
        "community_changes": community_changes,
        "warnings": warnings,
    }
