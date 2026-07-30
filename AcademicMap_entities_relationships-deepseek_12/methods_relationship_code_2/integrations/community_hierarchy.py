"""Step 2.5: build a hierarchical community layer from final entities/relations.

This module reads the Step 2 outputs (``keywords_global.txt`` and
``relationships.txt``), builds an undirected weighted entity graph, runs
recursive community detection, and writes ``communities.json``. The generated
community layer is additive: it does not rewrite entities or ontology
relationships.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import yaml

from . import neo4j_export
from ..resources import resource_path

DEFAULT_CONFIG: dict[str, Any] = {
    "algorithm": "leiden_recursive",
    "max_cluster_size": 10,
    "max_depth": 5,
    "resolution": 1.0,
    "seed": 3735928559,
    "include_isolated_entities": True,
    "orphan_strategy": "singleton",
}


@dataclass
class CommunityRecord:
    level: int
    community_id: int
    community_key: str
    parent: int
    children: list[int]
    title: str
    entity_ids: list[str]

    def to_json(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "community_id": self.community_id,
            "community_key": self.community_key,
            "parent": self.parent,
            "children": self.children,
            "title": self.title,
            "entity_ids": self.entity_ids,
            "size": len(self.entity_ids),
        }


def _config_path() -> Path:
    return resource_path("community_hierarchy.yaml")


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    path = Path(config_path).expanduser().resolve() if config_path else _config_path()
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"community hierarchy config must be a mapping: {path}")
        config.update(loaded)
    return config


def _read_relationship_graph(
    step2_dir: Path,
    entity_types: dict[str, str],
) -> tuple[nx.Graph, list[str], list[tuple[str, str, str]]]:
    rel_path = step2_dir / "relationships.txt"
    if not rel_path.is_file():
        raise FileNotFoundError(f"missing relationships file: {rel_path}")

    graph = nx.Graph()
    graph.add_nodes_from(entity_types)

    verb_patterns = neo4j_export._compile_verb_patterns(
        neo4j_export._load_verb_phrases_and_keys()
    )
    unparsed: list[str] = []
    orphan_edges: list[tuple[str, str, str]] = []
    edge_counts: Counter[tuple[str, str]] = Counter()

    with open(rel_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parsed = neo4j_export.parse_relationship_line(line, verb_patterns)
            if not parsed:
                unparsed.append(line)
                continue
            source, _rel_key, target = parsed
            if source not in entity_types or target not in entity_types:
                orphan_edges.append((source, target, line))
                continue
            if source == target:
                continue
            edge_counts[tuple(sorted((source, target)))] += 1

    for (source, target), weight in edge_counts.items():
        graph.add_edge(source, target, weight=weight)

    return graph, unparsed, orphan_edges


def _leiden_available() -> bool:
    try:
        import igraph  # noqa: F401
        import leidenalg  # noqa: F401
    except ImportError:
        return False
    return True


def _partition_with_leiden(
    graph: nx.Graph,
    nodes: list[str],
    *,
    resolution: float,
    seed: int,
) -> list[list[str]]:
    import igraph as ig
    import leidenalg

    # leidenalg passes the seed into a C signed int; keep YAML-friendly large
    # constants deterministic without overflowing the extension boundary.
    seed = int(seed) % (2**31 - 1)

    index = {node: i for i, node in enumerate(nodes)}
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for source, target, data in graph.subgraph(nodes).edges(data=True):
        edges.append((index[source], index[target]))
        weights.append(float(data.get("weight", 1.0)))

    ig_graph = ig.Graph(n=len(nodes), edges=edges, directed=False)
    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights if weights else None,
        resolution_parameter=resolution,
        seed=seed,
    )

    communities: list[list[str]] = []
    for membership in partition:
        communities.append(sorted(nodes[i] for i in membership))
    return communities


def _partition_with_louvain(
    graph: nx.Graph,
    nodes: list[str],
    *,
    resolution: float,
    seed: int,
) -> list[list[str]]:
    subgraph = graph.subgraph(nodes).copy()
    if subgraph.number_of_edges() == 0:
        return [[node] for node in sorted(nodes)]
    communities = nx.algorithms.community.louvain_communities(
        subgraph,
        weight="weight",
        resolution=resolution,
        seed=seed,
    )
    return [sorted(c) for c in communities]


def _partition_nodes(
    graph: nx.Graph,
    nodes: list[str],
    *,
    resolution: float,
    seed: int,
    use_leiden: bool,
) -> list[list[str]]:
    if len(nodes) <= 1:
        return [sorted(nodes)]
    if use_leiden:
        communities = _partition_with_leiden(
            graph,
            nodes,
            resolution=resolution,
            seed=seed,
        )
    else:
        communities = _partition_with_louvain(
            graph,
            nodes,
            resolution=resolution,
            seed=seed,
        )
    communities = [sorted(c) for c in communities if c]
    communities.sort(key=lambda c: (-len(c), c[0].lower()))
    return communities


def _build_hierarchy(
    graph: nx.Graph,
    config: dict[str, Any],
    *,
    use_leiden: bool,
) -> list[CommunityRecord]:
    max_cluster_size = int(config["max_cluster_size"])
    max_depth = int(config["max_depth"])
    resolution = float(config["resolution"])
    seed = int(config["seed"])

    records: list[CommunityRecord] = []
    next_id = 0

    def add_record(level: int, parent: int, nodes: list[str]) -> int:
        nonlocal next_id
        cid = next_id
        next_id += 1
        rec = CommunityRecord(
            level=level,
            community_id=cid,
            community_key=f"L{level}-C{cid}",
            parent=parent,
            children=[],
            title=f"Community L{level}-C{cid}",
            entity_ids=sorted(nodes),
        )
        records.append(rec)
        return cid

    def record_by_id(cid: int) -> CommunityRecord:
        return records[cid]

    def recurse(nodes: list[str], level: int, parent: int) -> list[int]:
        parts = _partition_nodes(
            graph,
            sorted(nodes),
            resolution=resolution,
            seed=seed + level,
            use_leiden=use_leiden,
        )
        if len(parts) <= 1:
            return [add_record(level, parent, sorted(nodes))]

        child_ids: list[int] = []
        for part in parts:
            cid = add_record(level, parent, part)
            child_ids.append(cid)
            if len(part) > max_cluster_size and level < max_depth:
                subparts = _partition_nodes(
                    graph,
                    part,
                    resolution=resolution,
                    seed=seed + level + cid + 1,
                    use_leiden=use_leiden,
                )
                if len(subparts) > 1:
                    grandchildren: list[int] = []
                    for sub_id in recurse(part, level + 1, cid):
                        grandchildren.append(sub_id)
                    record_by_id(cid).children = grandchildren
        return child_ids

    all_nodes = sorted(graph.nodes)
    if not all_nodes:
        return records
    recurse(all_nodes, 0, -1)
    return records


def _build_entity_membership(
    records: list[CommunityRecord],
) -> dict[str, list[dict[str, int]]]:
    membership: dict[str, list[dict[str, int]]] = {}
    for rec in records:
        for entity in rec.entity_ids:
            membership.setdefault(entity, []).append(
                {"level": rec.level, "community_id": rec.community_id}
            )
    for entries in membership.values():
        entries.sort(key=lambda x: (x["level"], x["community_id"]))
    return dict(sorted(membership.items(), key=lambda x: x[0].lower()))


def _write_community_cypher(path: Path, records: list[CommunityRecord]) -> None:
    lines: list[str] = [
        "// Auto-generated community import; append-only - does not modify Entity relationship edges."
    ]
    for rec in records:
        key = neo4j_export._escape_for_cypher_string(rec.community_key)
        title = neo4j_export._escape_for_cypher_string(rec.title)
        children = "[" + ", ".join(str(c) for c in rec.children) + "]"
        lines.append(
            f"MERGE (c:Community {{communityKey: '{key}'}})\n"
            f"SET c.level = {rec.level}, c.communityId = {rec.community_id}, "
            f"c.parent = {rec.parent}, c.size = {len(rec.entity_ids)}, "
            f"c.title = '{title}', c.children = {children};"
        )

    for rec in records:
        ckey = neo4j_export._escape_for_cypher_string(rec.community_key)
        for entity in rec.entity_ids:
            name = neo4j_export._escape_for_cypher_string(entity)
            lines.append(
                f"MATCH (e:Entity {{name: '{name}'}})\n"
                f"MATCH (c:Community {{communityKey: '{ckey}'}})\n"
                "MERGE (e)-[:IN_COMMUNITY]->(c);"
            )

    by_id = {rec.community_id: rec for rec in records}
    for rec in records:
        parent_key = neo4j_export._escape_for_cypher_string(rec.community_key)
        for child_id in rec.children:
            child = by_id.get(child_id)
            if not child:
                continue
            child_key = neo4j_export._escape_for_cypher_string(child.community_key)
            lines.append(
                f"MATCH (p:Community {{communityKey: '{parent_key}'}})\n"
                f"MATCH (c:Community {{communityKey: '{child_key}'}})\n"
                "MERGE (p)-[:HAS_CHILD]->(c);"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_community_detection(
    step2_dir: Path | str,
    *,
    config_path: Path | str | None = None,
) -> Path:
    """Run recursive community detection for a Step 2 output directory."""
    step2 = Path(step2_dir).expanduser().resolve()
    kw_path = step2 / "keywords_global.txt"
    if not kw_path.is_file():
        raise FileNotFoundError(f"missing keywords file: {kw_path}")

    config = load_config(config_path)
    entity_types = neo4j_export.parse_keywords_global(kw_path)
    graph, unparsed, orphan_edges = _read_relationship_graph(step2, entity_types)

    use_leiden = str(config.get("algorithm", "")).lower().startswith("leiden")
    if use_leiden and not _leiden_available():
        print(
            "[community_hierarchy] 未安装 igraph/leidenalg，降级使用 networkx Louvain；"
            "安装依赖后会自动使用 Leiden。",
            flush=True,
        )
        use_leiden = False

    records = _build_hierarchy(graph, config, use_leiden=use_leiden)
    actual_algorithm = "leiden_recursive" if use_leiden else "louvain_recursive"
    entity_membership = _build_entity_membership(records)

    out = {
        "config": {
            **config,
            "algorithm": actual_algorithm,
            "requested_algorithm": config.get("algorithm"),
        },
        "stats": {
            "entity_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "community_count": len(records),
            "unparsed_relations": len(unparsed),
            "orphan_relation_edges": len(orphan_edges),
        },
        "communities": [rec.to_json() for rec in records],
        "entity_membership": entity_membership,
    }

    out_path = step2 / "communities.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    cypher_path = step2 / "neo4j_communities.cypher"
    _write_community_cypher(cypher_path, records)

    print(
        f"[community_hierarchy] 已生成 {out_path}："
        f"{graph.number_of_nodes()} 个实体，{graph.number_of_edges()} 条边，"
        f"{len(records)} 个社区（{actual_algorithm}）。",
        flush=True,
    )
    if unparsed or orphan_edges:
        print(
            f"[community_hierarchy] 解析提示：unparsed={len(unparsed)}, "
            f"orphan_edges={len(orphan_edges)}。",
            flush=True,
        )
    return out_path


def main() -> None:
    if len(sys.argv) < 2:
        print(
            "用法：python community_hierarchy.py <step2_output_dir> [config.yaml]\n"
            "示例：python community_hierarchy.py ./new",
            flush=True,
        )
        sys.exit(1)
    cfg = sys.argv[2] if len(sys.argv) > 2 else None
    run_community_detection(sys.argv[1], config_path=cfg)


if __name__ == "__main__":
    main()
