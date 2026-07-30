"""Load extraction prompts and ontology resources without depending on CWD."""

from __future__ import annotations

from ..resources import resource_path


PROMPT_FILE = "single_extraction_prompt.txt"
ONTOLOGY_FILE = "ontology_entities.yaml"
RELATION_ONTOLOGY_FILE = "ontology_relations.yaml"
ORPHAN_PROMPTS_FILE = "orphan_diagnosis_prompts.yaml"
_ONTOLOGY_ENTITIES_DOC: dict | None = None
_ORPHAN_PROMPTS_CACHE: dict | None = None


def _ontology_entities_document() -> dict:
    """加载并缓存 ``ontology_entities.yaml``（实体类型、平局优先级等的单一数据源）。"""
    global _ONTOLOGY_ENTITIES_DOC
    if _ONTOLOGY_ENTITIES_DOC is not None:
        return _ONTOLOGY_ENTITIES_DOC
    try:
        import yaml
    except ImportError:
        raise ImportError("缺少 PyYAML，请先执行：pip install pyyaml")

    onto_path = resource_path(ONTOLOGY_FILE)
    if not onto_path.is_file():
        raise FileNotFoundError(f"找不到本体定义文件: {onto_path}")

    with open(onto_path, encoding="utf-8") as f:
        _ONTOLOGY_ENTITIES_DOC = yaml.safe_load(f) or {}

    return _ONTOLOGY_ENTITIES_DOC


def get_valid_entity_types() -> frozenset[str]:
    """合法实体类型名集合（与 ``ontology_entities.yaml`` 中 ``entity_types`` 的键一致）。"""
    onto = _ontology_entities_document()
    names = list((onto.get("entity_types") or {}).keys())
    if not names:
        raise ValueError(f"{ONTOLOGY_FILE} 中必须定义至少一个 entity_types 条目")
    return frozenset(names)


def _valid_entity_types_prompt_fragment() -> str:
    """供 ``single_extraction_prompt.txt`` 中 ``{{VALID_ENTITY_TYPES}}`` 替换，顺序与 YAML 中键顺序一致。"""
    onto = _ontology_entities_document()
    names = list((onto.get("entity_types") or {}).keys())
    if not names:
        raise ValueError(f"{ONTOLOGY_FILE} 中必须定义至少一个 entity_types 条目")
    return ", ".join(names)


def _render_ontology_block() -> str:
    """从 ontology_entities.yaml 读取实体类型定义，渲染为 prompt 内嵌的文本块。"""
    onto = _ontology_entities_document()

    lines = ["### Entity types"]
    for type_name, info in onto.get("entity_types", {}).items():
        defn = info.get("definition", "").strip().replace("\n", " ")
        examples = info.get("examples", [])
        exclude = info.get("exclude", [])
        ex_str = ", ".join(f'"{e}"' for e in examples[:5])
        line = f'- **{type_name}**: {defn} E.g., {ex_str}.'
        if exclude:
            excl_str = ", ".join(f'"{e}"' for e in exclude[:5])
            line += f' Exclude common terms such as: {excl_str}.'
        lines.append(line)

    lines.append("")
    lines.append("### What counts as a core entity")
    lines.append("- Include: entities that the paper specifically names, proposes, uses, evaluates on, or builds upon.")
    lines.append("- **Exclude**: generic academic verbs (e.g., \"propose\", \"achieve\"), vague adjectives, result descriptions, or terms that do not fit any type above.")

    rules = onto.get("disambiguation_rules", [])
    if rules:
        lines.append("")
        lines.append("### Classification rules")
        lines.append("- Every identified entity must be assigned exactly one type at the time of identification.")
        for rule in rules:
            lines.append(f"- {rule.strip()}")

    return "\n".join(lines)


def _render_relation_ontology_block() -> str:
    """从 ontology_relations.yaml 读取关系类型定义，渲染为 prompt 内嵌的文本块。"""
    try:
        import yaml
    except ImportError:
        raise ImportError("缺少 PyYAML，请先执行：pip install pyyaml")

    onto_path = resource_path(RELATION_ONTOLOGY_FILE)
    if not onto_path.is_file():
        raise FileNotFoundError(f"找不到关系本体定义文件: {onto_path}")

    with open(onto_path, encoding="utf-8") as f:
        onto = yaml.safe_load(f)

    lines = ["### Allowed relation types"]
    lines.append("You MUST only use the following relation verbs. Do not invent new verbs.")
    lines.append("")
    lines.append("| Verb | Definition | Domain → Range | Example |")
    lines.append("|------|-----------|---------------|---------|")

    for rel_name, info in onto.get("relation_types", {}).items():
        defn = info.get("definition", "").strip().replace("\n", " ")
        direction = info.get("direction", "")
        examples = info.get("examples", [])
        ex_str = examples[0] if examples else ""
        verb_display = rel_name.replace("_", " ")
        lines.append(f"| `{verb_display}` | {defn} | {direction} | {ex_str} |")

    rules = onto.get("disambiguation_rules", [])
    if rules:
        lines.append("")
        lines.append("### Relation disambiguation rules")
        for rule in rules:
            lines.append(f"- {rule.strip()}")

    return "\n".join(lines)


def _load_extraction_prompt() -> str:
    prompt_path = resource_path(PROMPT_FILE)
    if not prompt_path.is_file():
        raise FileNotFoundError(f"找不到提示词文件: {prompt_path}")
    template = prompt_path.read_text(encoding="utf-8")
    ontology_block = _render_ontology_block()
    relation_block = _render_relation_ontology_block()
    valid_types_str = _valid_entity_types_prompt_fragment()
    return (
        template.replace("{{ONTOLOGY}}", ontology_block)
        .replace("{{RELATION_ONTOLOGY}}", relation_block)
        .replace("{{VALID_ENTITY_TYPES}}", valid_types_str)
    )


def _load_orphan_prompts() -> dict:
    """加载 ``orphan_diagnosis_prompts.yaml`` 中的所有孤儿处理 prompt（带缓存）。"""
    global _ORPHAN_PROMPTS_CACHE
    if _ORPHAN_PROMPTS_CACHE is not None:
        return _ORPHAN_PROMPTS_CACHE
    try:
        import yaml
    except ImportError:
        raise ImportError("缺少 PyYAML，请先执行：pip install pyyaml")

    p = resource_path(ORPHAN_PROMPTS_FILE)
    if not p.is_file():
        raise FileNotFoundError(f"找不到孤儿诊断 prompt 文件: {p}")
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "keyword_orphan_classify" not in data or "relationship_orphan_diagnose" not in data:
        raise ValueError(
            f"{p} 必须同时定义 keyword_orphan_classify 与 relationship_orphan_diagnose"
        )
    _ORPHAN_PROMPTS_CACHE = data
    return data
