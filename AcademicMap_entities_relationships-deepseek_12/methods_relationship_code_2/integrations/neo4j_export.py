"""Step 3：将 Step 2 产物（relationships.txt + keywords_global.txt）导入 Neo4j。

依赖 Step 2 已写出标准化关系句与同义词后的全局关键词（实体类型标签）。
关系动词短语来自 ``ontology_relations.yaml`` 的键（下划线转空格），无法解析的句子写入 ``UnparsedStatement`` 节点。

环境变量（可选）：NEO4J_URI、NEO4J_USER、NEO4J_PASSWORD、NEO4J_DATABASE。
默认 bolt://localhost:7687 / neo4j / neo4j。

需要：pip install neo4j pyyaml

若未安装 neo4j 驱动或连接失败，将向 ``step2_dir/neo4j_import.cypher`` 写出批量 Cypher 供手动执行。
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import yaml

from ..resources import resource_path

# 抽取结果与本体制动词略有出入时的兜底映射（Neo4j 关系类型 = 键的大写形式）。
_EXTRA_VERB_SURFACE_TO_KEY: dict[str, str] = {
    "evaluated on": "evaluated_on",
}

_ENTITY_LINE = re.compile(r"^\s*(.+?)\s+\[([^\]]+)\]\s*$")


def _ontology_yaml_path() -> Path:
    return resource_path("ontology_relations.yaml")


def _surface_from_yaml_key(key: str) -> str:
    return key.replace("_", " ").strip()


def _load_verb_phrases_and_keys() -> list[tuple[str, str]]:
    """返回 [(surface_lower, yaml_key), ...]，surface 按长度降序，最长匹配优先。"""
    path = _ontology_yaml_path()
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    rel_types = doc.get("relation_types") or {}
    pairs: list[tuple[str, str]] = []
    for key in rel_types:
        if not isinstance(key, str):
            continue
        surf = _surface_from_yaml_key(key)
        pairs.append((surf.lower(), key))
    for surf, key in _EXTRA_VERB_SURFACE_TO_KEY.items():
        pairs.append((surf.lower(), key))
    pairs.sort(key=lambda x: len(x[0]), reverse=True)
    return pairs


def _rel_type_token(yaml_key: str) -> str:
    
    return yaml_key.upper()


def _cypher_entity_label(entity_type: str) -> str:
    t = entity_type.strip()
    if not t:
        raise ValueError(
            "_cypher_entity_label 收到空 entity_type；上游 Step 1/Step 2 必须为每个"
            "实体提供合法类型（不允许 Unknown 兜底）"
        )
    return re.sub(r"[^\w]", "_", t)


def parse_keywords_global(path: Path) -> dict[str, str]:
    """解析 keywords_global.txt：实体显示名 -> 本体类型（后出现覆盖先出现）。"""
    entity_types: dict[str, str] = {}
    if not path.is_file():
        return entity_types
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = _ENTITY_LINE.match(line)
            if not m:
                continue
            name, etype = m.group(1).strip(), m.group(2).strip()
            if name:
                entity_types[name] = etype
    return entity_types


def _compile_verb_patterns(
    verb_pairs: list[tuple[str, str]],
) -> list[tuple[re.Pattern[str], str]]:
    out: list[tuple[re.Pattern[str], str]] = []
    for surf_lower, key in verb_pairs:

        def pat_for(s: str) -> str:
            return r"(?<![A-Za-z0-9])" + re.escape(s) + r"(?![A-Za-z0-9])"

        rx = re.compile(pat_for(surf_lower), re.IGNORECASE)
        out.append((rx, key))
    return out


def parse_relationship_line(
    line: str,
    verb_patterns: list[tuple[re.Pattern[str], str]],
) -> tuple[str, str, str] | None:
    """解析 ``Subject verb Object.`` → (subject, yaml_rel_key, object)。"""
    s = line.strip()
    if not s:
        return None
    if s.endswith("."):
        s = s[:-1].strip()
    for rx, key in verb_patterns:
        m = rx.search(s)
        if not m:
            continue
        i, j = m.span()
        left = s[:i].strip()
        right = s[j:].strip()
        if left and right:
            return left, key, right
    return None


def _tx_merge_entities(tx, entity_types: dict[str, str]) -> None:
    for name, et in entity_types.items():
        lab = _cypher_entity_label(et)
        q = (
            f"MERGE (e:`Entity`:`{lab}` {{name: $name}})\n"
            "SET e.entityType = $etype"
        )
        tx.run(q, name=name, etype=et)


def _tx_merge_rels(
    tx,
    triple_agg: dict[tuple[str, str, str], list[str]],
) -> None:
    for (subj, rkey, obj), lines in triple_agg.items():
        rt = _rel_type_token(rkey)
        merged = json.dumps(lines, ensure_ascii=False)
        cnt = len(lines)
        q = (
            "MATCH (a:Entity {name: $subj})\n"
            "MATCH (b:Entity {name: $obj})\n"
            f"MERGE (a)-[r:`{rt}`]->(b)\n"
            "SET r.sourceStatements = $merged\n"
            "SET r.count = $cnt"
        )
        tx.run(q, subj=subj, obj=obj, merged=merged, cnt=cnt)


def _escape_for_cypher_string(s: str) -> str:
    return s.replace("\\", "\\\\").replace("'", "\\'")


def _write_cypher_file(
    path: Path,
    entity_types: dict[str, str],
    triple_keys: list[tuple[str, str, str]],
    unparsed: list[str],
) -> None:
    lines_out: list[str] = ["// Auto-generated; strings use escaped quotes — review before running."]
    for name, et in sorted(entity_types.items()):
        lab = _cypher_entity_label(et)
        n = _escape_for_cypher_string(name)
        etr = _escape_for_cypher_string(et)
        lines_out.append(
            f"MERGE (e:`Entity`:`{lab}` {{name: '{n}'}})\n"
            f"SET e.entityType = '{etr}';"
        )

    for subj, rkey, obj in triple_keys:
        rt = _rel_type_token(rkey)
        s = _escape_for_cypher_string(subj)
        o = _escape_for_cypher_string(obj)
        lines_out.append(
            f"MATCH (a:Entity {{name: '{s}'}}),(b:Entity {{name: '{o}'}})\n"
            f"MERGE (a)-[r:`{rt}`]->(b);"
        )

    for u in unparsed:
        t = _escape_for_cypher_string(u)
        lines_out.append(f"MERGE (u:UnparsedStatement {{text: '{t}'}});")

    path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    print(f"[neo4j_export] 已写出 {path}", flush=True)


def _write_community_cypher_file(path: Path, communities_doc: dict) -> None:
    lines_out: list[str] = [
        "// Auto-generated community import; append-only - does not modify Entity relationship edges."
    ]
    communities = communities_doc.get("communities") or []
    by_id = {c.get("community_id"): c for c in communities}

    for c in communities:
        key = _escape_for_cypher_string(str(c.get("community_key", "")))
        title = _escape_for_cypher_string(str(c.get("title", key)))
        level = int(c.get("level", 0))
        cid = int(c.get("community_id", -1))
        parent = int(c.get("parent", -1))
        size = int(c.get("size", len(c.get("entity_ids") or [])))
        children = c.get("children") or []
        child_literal = "[" + ", ".join(str(int(x)) for x in children) + "]"
        lines_out.append(
            f"MERGE (c:Community {{communityKey: '{key}'}})\n"
            f"SET c.level = {level}, c.communityId = {cid}, c.parent = {parent}, "
            f"c.size = {size}, c.title = '{title}', c.children = {child_literal};"
        )

    for c in communities:
        key = _escape_for_cypher_string(str(c.get("community_key", "")))
        for entity in c.get("entity_ids") or []:
            name = _escape_for_cypher_string(str(entity))
            lines_out.append(
                f"MATCH (e:Entity {{name: '{name}'}})\n"
                f"MATCH (c:Community {{communityKey: '{key}'}})\n"
                "MERGE (e)-[:IN_COMMUNITY]->(c);"
            )

    for c in communities:
        parent_key = _escape_for_cypher_string(str(c.get("community_key", "")))
        for child_id in c.get("children") or []:
            child = by_id.get(child_id)
            if not child:
                continue
            child_key = _escape_for_cypher_string(str(child.get("community_key", "")))
            lines_out.append(
                f"MATCH (p:Community {{communityKey: '{parent_key}'}})\n"
                f"MATCH (c:Community {{communityKey: '{child_key}'}})\n"
                "MERGE (p)-[:HAS_CHILD]->(c);"
            )

    path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    print(f"[neo4j_export] 已写出 {path}", flush=True)


def _tx_merge_communities(tx, communities_doc: dict) -> None:
    communities = communities_doc.get("communities") or []
    by_id = {c.get("community_id"): c for c in communities}

    for c in communities:
        tx.run(
            "MERGE (c:Community {communityKey: $key})\n"
            "SET c.level = $level, c.communityId = $cid, c.parent = $parent, "
            "c.size = $size, c.title = $title, c.children = $children",
            key=c.get("community_key"),
            level=int(c.get("level", 0)),
            cid=int(c.get("community_id", -1)),
            parent=int(c.get("parent", -1)),
            size=int(c.get("size", len(c.get("entity_ids") or []))),
            title=c.get("title") or c.get("community_key"),
            children=[int(x) for x in (c.get("children") or [])],
        )

    for c in communities:
        community_key = c.get("community_key")
        for entity in c.get("entity_ids") or []:
            tx.run(
                "MATCH (e:Entity {name: $entity})\n"
                "MATCH (c:Community {communityKey: $community_key})\n"
                "MERGE (e)-[:IN_COMMUNITY]->(c)",
                entity=entity,
                community_key=community_key,
            )

    for c in communities:
        parent_key = c.get("community_key")
        for child_id in c.get("children") or []:
            child = by_id.get(child_id)
            if not child:
                continue
            tx.run(
                "MATCH (p:Community {communityKey: $parent_key})\n"
                "MATCH (c:Community {communityKey: $child_key})\n"
                "MERGE (p)-[:HAS_CHILD]->(c)",
                parent_key=parent_key,
                child_key=child.get("community_key"),
            )


def _ok_community_reports(reports_doc: dict) -> list[dict]:
    reports = reports_doc.get("reports") or []
    return [
        r for r in reports
        if r.get("status") == "ok" and r.get("community_key")
    ]


def _write_community_reports_cypher_file(path: Path, reports_doc: dict) -> None:
    lines_out: list[str] = [
        "// Auto-generated community report import; updates Community report properties only."
    ]
    for report in _ok_community_reports(reports_doc):
        key = _escape_for_cypher_string(str(report.get("community_key", "")))
        title = _escape_for_cypher_string(str(report.get("title", "")))
        summary = _escape_for_cypher_string(str(report.get("summary", "")))
        rating_explanation = _escape_for_cypher_string(
            str(report.get("rating_explanation", ""))
        )
        findings_json = _escape_for_cypher_string(
            json.dumps(report.get("findings") or [], ensure_ascii=False)
        )
        full_content_json = _escape_for_cypher_string(
            str(report.get("full_content_json", ""))
        )
        rating = float(report.get("rating", 0.0))
        lines_out.append(
            f"MATCH (c:Community {{communityKey: '{key}'}})\n"
            f"SET c.reportStatus = 'ok', c.reportTitle = '{title}', "
            f"c.reportSummary = '{summary}', c.reportRating = {rating}, "
            f"c.reportRatingExplanation = '{rating_explanation}', "
            f"c.reportFindingsJson = '{findings_json}', "
            f"c.reportFullContentJson = '{full_content_json}', "
            f"c.title = '{title}';"
        )

    path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    print(f"[neo4j_export] 已写出 {path}", flush=True)


def _tx_merge_community_reports(tx, reports_doc: dict) -> None:
    for report in _ok_community_reports(reports_doc):
        tx.run(
            "MATCH (c:Community {communityKey: $community_key})\n"
            "SET c.reportStatus = 'ok', "
            "c.reportTitle = $title, "
            "c.reportSummary = $summary, "
            "c.reportRating = $rating, "
            "c.reportRatingExplanation = $rating_explanation, "
            "c.reportFindingsJson = $findings_json, "
            "c.reportFullContentJson = $full_content_json, "
            "c.title = $title",
            community_key=report.get("community_key"),
            title=report.get("title"),
            summary=report.get("summary"),
            rating=float(report.get("rating", 0.0)),
            rating_explanation=report.get("rating_explanation"),
            findings_json=json.dumps(report.get("findings") or [], ensure_ascii=False),
            full_content_json=report.get("full_content_json"),
        )


def run_import_from_step2_output_dir(
    step2_dir: Path | str,
    *,
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
    write_cypher_fallback: bool = True,
) -> Path | None:
    """读取 ``step2_dir`` 下的 ``keywords_global.txt`` 与 ``relationships.txt``，写入 Neo4j。

    返回：若写出 fallback Cypher 文件则为其路径；否则 None。
    """
    step2 = Path(step2_dir).expanduser().resolve()
    kw_path = step2 / "keywords_global.txt"
    rel_path = step2 / "relationships.txt"

    if not rel_path.is_file():
        print(f"[neo4j_export] 跳过：未找到 {rel_path}", flush=True)
        return None

    entity_types = parse_keywords_global(kw_path)
    verb_pairs = _load_verb_phrases_and_keys()
    verb_patterns = _compile_verb_patterns(verb_pairs)

    triple_agg: dict[tuple[str, str, str], list[str]] = {}
    unparsed: list[str] = []

    with open(rel_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            p = parse_relationship_line(line, verb_patterns)
            if p:
                subj, rkey, obj = p
                triple_agg.setdefault((subj, rkey, obj), []).append(line)
            else:
                unparsed.append(line)

    mentioned: set[str] = set()
    for (s, _, o) in triple_agg:
        mentioned.add(s)
        mentioned.add(o)

    orphan_entities = {n for n in mentioned if n not in entity_types}
    if orphan_entities:
        # 上游 (Step 1 / Step 2) 应已通过 orphan_diagnosis_prompts.yaml 中的 A/B/C
        # 诊断把所有端点统一到 keywords_global.txt 里。这里只做最终 sanity 报告，
        # 不再做任何修补 / 兜底；对应关系边 MATCH 时将查不到实体而自然被忽略。
        print(
            f"[neo4j_export] ERROR: {len(orphan_entities)} 个关系端点未在"
            f" keywords_global.txt 中找到类型，对应关系边将无法 MERGE。"
            f"请回查 Step 1 的孤儿端点诊断与 Step 2 的同义词统一是否生效。"
            f" 端点示例: {sorted(orphan_entities)[:5]}",
            flush=True,
        )

    uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = user or os.environ.get("NEO4J_USER", "neo4j")
    password = password or os.environ.get("NEO4J_PASSWORD", "neo4j")
    db = os.environ.get("NEO4J_DATABASE") or None
    fallback_path = step2 / "neo4j_import.cypher"
    triple_keys = list(triple_agg.keys())

    try:
        from neo4j import GraphDatabase  # type: ignore import-not-found
    except ImportError:
        print("[neo4j_export] 未安装 neo4j 驱动，写出 Cypher 文件。", flush=True)
        _write_cypher_file(fallback_path, entity_types, triple_keys, unparsed)
        return fallback_path

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
    except Exception as e:
        es = str(e)
        hint = ""
        if "Unauthorized" in es or "authentication failure" in es.lower():
            hint = (
                " 提示：脚本默认密码为 neo4j；若你已改过 Neo4j 登录密码，"
                "请在运行 main / neo4j_export 前设置环境变量 "
                "NEO4J_PASSWORD（必要时 NEO4J_USER、NEO4J_URI）。"
            )
        print(f"[neo4j_export] 无法连接 Neo4j（{e}）。{hint}\n写出 Cypher 文件。", flush=True)
        driver.close()
        if write_cypher_fallback:
            _write_cypher_file(fallback_path, entity_types, triple_keys, unparsed)
            return fallback_path
        return None

    session_kw: dict = {}
    if db:
        session_kw["database"] = db

    with driver.session(**session_kw) as session:
        session.execute_write(lambda tx: _tx_merge_entities(tx, entity_types))
        session.execute_write(lambda tx: _tx_merge_rels(tx, triple_agg))

        if unparsed:

            def ut(tx):
                for line in unparsed:
                    tx.run("MERGE (u:UnparsedStatement {text: $t})", t=line)

            session.execute_write(ut)

    driver.close()
    print(
        f"[neo4j_export] 已导入：{len(entity_types)} 个实体，"
        f"{len(triple_agg)} 条关系三元组，UnparsedStatement {len(unparsed)} 条。URI={uri}",
        flush=True,
    )
    return None


def run_import_communities_from_step2_output_dir(
    step2_dir: Path | str,
    *,
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
    write_cypher_fallback: bool = True,
) -> Path | None:
    """读取 ``communities.json``，向 Neo4j 追加 Community 层。

    该函数只创建/更新 ``Community`` 节点、``IN_COMMUNITY`` 和 ``HAS_CHILD`` 关系，
    不修改已有 Entity 节点之间的本体关系。
    """
    step2 = Path(step2_dir).expanduser().resolve()
    communities_path = step2 / "communities.json"
    fallback_path = step2 / "neo4j_communities.cypher"

    if not communities_path.is_file():
        print(f"[neo4j_export] 社区导入跳过：未找到 {communities_path}", flush=True)
        return None

    with open(communities_path, encoding="utf-8") as f:
        communities_doc = json.load(f)

    communities = communities_doc.get("communities") or []
    if not communities:
        print(f"[neo4j_export] 社区导入跳过：{communities_path} 中无 communities", flush=True)
        if write_cypher_fallback:
            _write_community_cypher_file(fallback_path, communities_doc)
            return fallback_path
        return None

    uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = user or os.environ.get("NEO4J_USER", "neo4j")
    password = password or os.environ.get("NEO4J_PASSWORD", "neo4j")
    db = os.environ.get("NEO4J_DATABASE") or None

    try:
        from neo4j import GraphDatabase  # type: ignore import-not-found
    except ImportError:
        print("[neo4j_export] 未安装 neo4j 驱动，写出社区 Cypher 文件。", flush=True)
        _write_community_cypher_file(fallback_path, communities_doc)
        return fallback_path

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
    except Exception as e:
        print(f"[neo4j_export] 无法连接 Neo4j（{e}）。写出社区 Cypher 文件。", flush=True)
        driver.close()
        if write_cypher_fallback:
            _write_community_cypher_file(fallback_path, communities_doc)
            return fallback_path
        return None

    session_kw: dict = {}
    if db:
        session_kw["database"] = db

    with driver.session(**session_kw) as session:
        session.execute_write(lambda tx: _tx_merge_communities(tx, communities_doc))

    driver.close()
    membership_count = sum(len(c.get("entity_ids") or []) for c in communities)
    child_count = sum(len(c.get("children") or []) for c in communities)
    print(
        f"[neo4j_export] 已导入社区层：{len(communities)} 个 Community，"
        f"IN_COMMUNITY {membership_count} 条，HAS_CHILD {child_count} 条。URI={uri}",
        flush=True,
    )
    return None


def run_import_community_reports_from_step2_output_dir(
    step2_dir: Path | str,
    *,
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
    write_cypher_fallback: bool = True,
) -> Path | None:
    """读取 ``community_reports.json``，把报告内容写入对应 Community 节点属性。"""
    step2 = Path(step2_dir).expanduser().resolve()
    reports_path = step2 / "community_reports.json"
    fallback_path = step2 / "neo4j_community_reports.cypher"

    if not reports_path.is_file():
        print(f"[neo4j_export] 社区报告导入跳过：未找到 {reports_path}", flush=True)
        return None

    with open(reports_path, encoding="utf-8") as f:
        reports_doc = json.load(f)

    ok_reports = _ok_community_reports(reports_doc)
    if not ok_reports:
        print(f"[neo4j_export] 社区报告导入跳过：无成功报告", flush=True)
        if write_cypher_fallback:
            _write_community_reports_cypher_file(fallback_path, reports_doc)
            return fallback_path
        return None

    uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = user or os.environ.get("NEO4J_USER", "neo4j")
    password = password or os.environ.get("NEO4J_PASSWORD", "neo4j")
    db = os.environ.get("NEO4J_DATABASE") or None

    try:
        from neo4j import GraphDatabase  # type: ignore import-not-found
    except ImportError:
        print("[neo4j_export] 未安装 neo4j 驱动，写出社区报告 Cypher 文件。", flush=True)
        _write_community_reports_cypher_file(fallback_path, reports_doc)
        return fallback_path

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
    except Exception as e:
        print(f"[neo4j_export] 无法连接 Neo4j（{e}）。写出社区报告 Cypher 文件。", flush=True)
        driver.close()
        if write_cypher_fallback:
            _write_community_reports_cypher_file(fallback_path, reports_doc)
            return fallback_path
        return None

    session_kw: dict = {}
    if db:
        session_kw["database"] = db

    with driver.session(**session_kw) as session:
        session.execute_write(lambda tx: _tx_merge_community_reports(tx, reports_doc))

    driver.close()
    print(
        f"[neo4j_export] 已导入社区报告：{len(ok_reports)} 个 Community report。URI={uri}",
        flush=True,
    )
    return None


def main() -> None:
    if len(sys.argv) < 2:
        print(
            "用法：python neo4j_export.py <step2_output_dir>\n"
            "示例：python neo4j_export.py ./new",
            flush=True,
        )
        sys.exit(1)
    run_import_from_step2_output_dir(sys.argv[1])


if __name__ == "__main__":
    main()
