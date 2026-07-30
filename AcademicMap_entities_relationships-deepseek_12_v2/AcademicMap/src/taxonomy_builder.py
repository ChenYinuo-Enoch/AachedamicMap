import json
import re
from collections import Counter
from typing import Dict, List, Tuple

import networkx as nx

from src.extractor import query_json


MAX_TOP_THEMES = 8

TOP_THEME_FALLBACKS = [
    "large models",
    "machine learning",
    "computer vision",
    "multimodal ai",
    "ai for science",
    "robotics",
    "medical ai",
    "other ai research",
]

MAINSTREAM_METHOD_FAMILIES = [
    "Transformers",
    "Diffusion Models",
    "Large Language Models",
    "Vision-Language Models",
    "Multimodal Foundation Models",
    "Gaussian Splatting and Neural Rendering",
    "State Space Models",
    "Graph Neural Networks",
    "Contrastive and Self-Supervised Learning",
    "Optimization-Based Methods",
    "Generative Models",
    "Representation Learning",
    "Detection and Segmentation Architectures",
    "3D Reconstruction and Geometry Methods",
    "Adversarial and Robustness Methods",
    "Data-Centric Learning",
    "Reinforcement Learning and Policy Learning",
    "Classical Machine Learning Methods",
    "Neural Network Architectures",
    "Other Mainstream Methods",
]


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "-", str(text or "").strip().lower()).strip("-")
    return cleaned or "unknown"


def _clean_label(text: str, fallback: str) -> str:
    value = str(text or "").strip()
    if not value:
        return fallback
    value = re.sub(r"\s+", " ", value)
    return value


def _safe_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _canonicalize_method_family(label: str, method_type: str = "", core_technique: str = "") -> str:
    text = " ".join([str(label or ""), str(method_type or ""), str(core_technique or "")]).lower()

    keyword_rules = [
        ("Diffusion Models", ["diffusion", "score-based", "denoising"]),
        ("Large Language Models", ["large language model", "llm", "language model"]),
        ("Vision-Language Models", ["vision-language", "vision language", "vlm", "visual question answering"]),
        ("Multimodal Foundation Models", ["multimodal", "multi-modal", "cross-modal", "foundation model"]),
        ("Gaussian Splatting and Neural Rendering", ["gaussian splatting", "2dgs", "3dgs", "neural rendering", "avatar", "rendering"]),
        ("State Space Models", ["state space", "mamba", "selective state"]),
        ("Graph Neural Networks", ["graph neural", "gnn", "graph"]),
        ("Contrastive and Self-Supervised Learning", ["contrastive", "self-supervised", "self supervised", "unsupervised"]),
        ("Optimization-Based Methods", ["optimization", "gradient", "proximal", "regression", "parameter optimization", "minimum score"]),
        ("Generative Models", ["generative", "generation", "flow matching", "flow-based", "gan"]),
        ("Representation Learning", ["representation", "embedding", "feature learning", "semantic update"]),
        ("Detection and Segmentation Architectures", ["detection", "segmentation", "occupancy", "mask", "detector"]),
        ("3D Reconstruction and Geometry Methods", ["3d", "geometry", "reconstruction", "pose", "depth", "stereo", "lidar"]),
        ("Adversarial and Robustness Methods", ["adversarial", "robust", "robustness", "attack", "defense", "ood", "out-of-distribution"]),
        ("Data-Centric Learning", ["dataset", "data collection", "distillation", "annotation", "benchmark"]),
        ("Reinforcement Learning and Policy Learning", ["reinforcement", "policy", "control", "manipulation"]),
        ("Transformers", ["transformer", "attention"]),
        ("Neural Network Architectures", ["cnn", "convolution", "neural network", "deep learning", "network architecture"]),
        ("Classical Machine Learning Methods", ["kernel", "classical", "regression"]),
    ]

    for canonical, keywords in keyword_rules:
        if any(keyword in text for keyword in keywords):
            return canonical

    cleaned = _clean_label(label, "")
    if cleaned in MAINSTREAM_METHOD_FAMILIES:
        return cleaned
    return "Other Mainstream Methods"


def derive_top_theme_mapping(records: List[Dict], provider: str, config, max_top_themes: int = MAX_TOP_THEMES) -> Dict[str, str]:
    candidates = Counter(_clean_label(r.get("research_topic", ""), "other ai research") for r in records)
    if not candidates:
        return {}

    prompt = (
        "You are consolidating broad research topics for a paper taxonomy.\n"
        f"Create at most {max_top_themes} canonical top-level themes.\n"
        "Return STRICT JSON with schema:\n"
        "{\n"
        '  "themes": [\n'
        '    {"name": "...", "aliases": ["topic candidate 1", "topic candidate 2"]}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- names must be broad and stable.\n"
        "- keep unrelated areas separate.\n"
        "- merge only genuinely similar candidates.\n"
        "- every candidate must appear in exactly one aliases list.\n"
        "- prefer concise English labels.\n"
        f"Candidate topics with counts:\n{json.dumps(candidates.most_common(), ensure_ascii=False)}"
    )

    try:
        payload = query_json(
            prompt=prompt,
            provider=provider,
            config=config,
            system_prompt="Return exactly one JSON object that groups all candidate topics into canonical themes.",
        )
        mapping: Dict[str, str] = {}
        themes = payload.get("themes", [])
        if isinstance(themes, list):
            for item in themes:
                if not isinstance(item, dict):
                    continue
                canonical = _clean_label(item.get("name", ""), "")
                if not canonical:
                    continue
                aliases = item.get("aliases", [])
                if not isinstance(aliases, list):
                    aliases = []
                for alias in aliases:
                    normalized = _clean_label(alias, "")
                    if normalized:
                        mapping[normalized] = canonical
        if mapping:
            for candidate in candidates:
                mapping.setdefault(candidate, candidate)
            return mapping
    except Exception:
        pass

    fallback_mapping: Dict[str, str] = {}
    ordered_fallbacks = TOP_THEME_FALLBACKS[:max_top_themes]
    for candidate in candidates:
        lowered = candidate.lower()
        mapped = "other ai research"
        if any(token in lowered for token in ["llm", "vlm", "mllm", "large", "language model", "foundation model", "moe"]):
            mapped = "large models"
        elif any(token in lowered for token in ["science", "biology", "chemistry", "physics", "material", "drug", "protein"]):
            mapped = "ai for science"
        elif any(token in lowered for token in ["robot", "autonomous", "navigation", "control"]):
            mapped = "robotics"
        elif any(token in lowered for token in ["medical", "health", "clinical"]):
            mapped = "medical ai"
        elif any(token in lowered for token in ["vision", "image", "video", "3d"]):
            mapped = "computer vision"
        elif any(token in lowered for token in ["multimodal", "vision-language", "vision language"]):
            mapped = "multimodal ai"
        elif any(token in lowered for token in ["learning", "optimization", "inference", "reasoning"]):
            mapped = "machine learning"
        if mapped not in ordered_fallbacks:
            mapped = ordered_fallbacks[-1]
        fallback_mapping[candidate] = mapped
    return fallback_mapping


def _existing_label_by_case(labels: List[str]) -> Dict[str, str]:
    return {_clean_label(label, "").casefold(): _clean_label(label, "") for label in labels if _clean_label(label, "")}


def _match_existing_label(label: str, existing_labels: List[str]) -> str:
    cleaned = _clean_label(label, "")
    if not cleaned:
        return ""
    return _existing_label_by_case(existing_labels).get(cleaned.casefold(), "")


def _theme_context(records: List[Dict]) -> List[Dict]:
    grouped: Dict[str, Dict[str, Counter]] = {}
    for record in records:
        theme = _clean_label(record.get("top_theme", ""), "")
        if not theme:
            continue
        item = grouped.setdefault(
            theme,
            {
                "paper_count": Counter(),
                "research_topics": Counter(),
                "research_fields": Counter(),
                "method_families": Counter(),
            },
        )
        item["paper_count"]["count"] += 1
        item["research_topics"][_clean_label(record.get("topic_candidate", "") or record.get("research_topic", ""), "")] += 1
        item["research_fields"][_clean_label(record.get("research_field", ""), "")] += 1
        item["method_families"][_clean_label(record.get("method_family", ""), "")] += 1

    context = []
    for theme, counters in sorted(grouped.items(), key=lambda pair: pair[0].lower()):
        context.append(
            {
                "top_theme": theme,
                "paper_count": counters["paper_count"]["count"],
                "research_topics": [x for x, _ in counters["research_topics"].most_common(8) if x],
                "research_fields": [x for x, _ in counters["research_fields"].most_common(8) if x],
                "method_families": [x for x, _ in counters["method_families"].most_common(8) if x],
            }
        )
    return context


def _fallback_incremental_theme(candidate: str, existing_themes: List[str]) -> str:
    candidate_clean = _clean_label(candidate, "other ai research")
    lowered = candidate_clean.lower()
    for theme in existing_themes:
        theme_lower = theme.lower()
        if theme_lower == lowered or theme_lower in lowered or lowered in theme_lower:
            return theme

    keyword_targets = [
        (["llm", "language model", "large model", "foundation model", "agent"], ["large", "language", "model", "agent"]),
        (["science", "biology", "chemistry", "physics", "material", "drug", "protein", "pde"], ["science", "biology", "chemistry", "physics", "protein"]),
        (["vision", "image", "video", "3d", "rendering"], ["vision", "image", "video", "3d", "graphics"]),
        (["robot", "manipulation", "control"], ["robot", "control"]),
        (["learning", "optimization", "reasoning", "inference"], ["machine", "learning", "optimization", "reasoning"]),
    ]
    for candidate_tokens, theme_tokens in keyword_targets:
        if any(token in lowered for token in candidate_tokens):
            for theme in existing_themes:
                theme_lower = theme.lower()
                if any(token in theme_lower for token in theme_tokens):
                    return theme
    return candidate_clean


def derive_incremental_top_theme_mapping(
    existing_records: List[Dict],
    new_records: List[Dict],
    provider: str,
    config,
) -> Dict[str, str]:
    """Map new research_topic candidates onto fixed existing top_theme labels.

    This is the incremental counterpart of ``derive_top_theme_mapping``.  Existing
    top_theme names are treated as anchors: the model may assign a new candidate
    to an anchor or propose a genuinely new broad theme, but it must not rename
    existing themes.
    """
    candidates = Counter(_clean_label(record.get("research_topic", ""), "other ai research") for record in new_records)
    if not candidates:
        return {}

    existing_themes = sorted(
        {
            _clean_label(record.get("top_theme", ""), "")
            for record in existing_records
            if _clean_label(record.get("top_theme", ""), "")
        },
        key=str.lower,
    )
    if not existing_themes:
        return derive_top_theme_mapping(new_records, provider=provider, config=config)

    prompt = (
        "You are incrementally assigning new paper research_topic candidates to an existing paper taxonomy.\n"
        "Existing top_theme labels are fixed anchors. Do not rename, split, merge, or reinterpret existing labels.\n"
        "For each candidate, choose one existing top_theme if it reasonably fits. Create a new top_theme only when the candidate is clearly outside every existing theme.\n"
        "Return STRICT JSON with schema:\n"
        "{\n"
        '  "assignments": [\n'
        '    {"research_topic": "candidate", "top_theme": "existing label or new broad label", "is_new_top_theme": false}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Every candidate must appear exactly once.\n"
        "- If is_new_top_theme is false, top_theme must exactly equal one of the existing top_theme labels.\n"
        "- Prefer existing themes over near-duplicate new labels.\n"
        "- New top_theme labels must be broad, concise, and stable; never create a paper-specific theme.\n"
        f"Existing top_theme context:\n{json.dumps(_theme_context(existing_records), ensure_ascii=False)}\n"
        f"New research_topic candidates with counts:\n{json.dumps(candidates.most_common(), ensure_ascii=False)}"
    )

    mapping: Dict[str, str] = {}
    try:
        payload = query_json(
            prompt=prompt,
            provider=provider,
            config=config,
            system_prompt="Return exactly one JSON object assigning new research_topic candidates to fixed taxonomy anchors.",
        )
        assignments = payload.get("assignments", [])
        if isinstance(assignments, list):
            for item in assignments:
                if not isinstance(item, dict):
                    continue
                candidate = _clean_label(item.get("research_topic", ""), "")
                if candidate not in candidates:
                    continue
                proposed = _clean_label(item.get("top_theme", ""), "")
                existing_match = _match_existing_label(proposed, existing_themes)
                if existing_match:
                    mapping[candidate] = existing_match
                elif proposed:
                    fallback = _fallback_incremental_theme(candidate, existing_themes)
                    fallback_existing = _match_existing_label(fallback, existing_themes)
                    mapping[candidate] = fallback_existing or proposed
    except Exception:
        mapping = {}

    for candidate in candidates:
        mapping.setdefault(candidate, _fallback_incremental_theme(candidate, existing_themes))
    return mapping


def _taxonomy_key(*parts: str) -> str:
    return "||".join(_clean_label(part, "") for part in parts)


def _build_count_rows(records: List[Dict]) -> List[Dict]:
    counts = Counter(
        (
            _clean_label(r.get("top_theme", ""), "other ai research"),
            _clean_label(r.get("research_field", ""), "general field"),
            _clean_label(r.get("method_family", ""), "general method"),
            _clean_label(r.get("method_design", ""), r.get("core_technique", "") or "general design"),
        )
        for r in records
    )
    rows = []
    for (theme, field, family, design), count in counts.most_common():
        rows.append(
            {
                "top_theme": theme,
                "research_field": field,
                "method_family": family,
                "method_design": design,
                "count": count,
            }
        )
    return rows


def derive_taxonomy_label_mapping(records: List[Dict], provider: str, config) -> Dict[str, Dict[str, str]]:
    rows = _build_count_rows(records)
    if not rows:
        return {"fields": {}, "families": {}, "designs": {}}

    prompt = (
        "You are normalizing a paper taxonomy for AI/CV top-conference papers.\n"
        "The target hierarchy is fixed: top_theme -> research_field -> method_family -> method_design -> paper.\n"
        "Normalize labels so the taxonomy is useful for browsing and does not split into many tiny categories.\n"
        "Return STRICT JSON with schema:\n"
        "{\n"
        '  "items": [\n'
        "    {\n"
        '      "top_theme": "original top theme",\n'
        '      "research_field": "original research field",\n'
        '      "method_family": "original method family",\n'
        '      "method_design": "original method design",\n'
        '      "canonical_research_field": "...",\n'
        '      "canonical_method_family": "...",\n'
        '      "canonical_method_design": "..."\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Preserve top_theme values; only normalize the lower three taxonomy levels.\n"
        "- canonical_research_field should be a recognized research area or application direction.\n"
        "- canonical_method_family must be one of the allowed mainstream method families below.\n"
        f"- Allowed method families: {json.dumps(MAINSTREAM_METHOD_FAMILIES, ensure_ascii=False)}.\n"
        "- Merge aliases and overly narrow method families into broader mainstream families.\n"
        "- canonical_method_design should be more specific than method_family, but still reusable across papers; avoid long one-off paper module names unless no broader reusable design is clear.\n"
        "- Every input row must appear exactly once in items.\n"
        "- Prefer concise English labels in Title Case.\n"
        f"Input rows with counts:\n{json.dumps(rows, ensure_ascii=False)}"
    )

    try:
        payload = query_json(
            prompt=prompt,
            provider=provider,
            config=config,
            system_prompt="Return exactly one JSON object that canonicalizes taxonomy labels.",
        )
    except Exception:
        return {"fields": {}, "families": {}, "designs": {}}

    fields: Dict[str, str] = {}
    families: Dict[str, str] = {}
    designs: Dict[str, str] = {}

    items = payload.get("items", [])
    if not isinstance(items, list):
        return {"fields": {}, "families": {}, "designs": {}}

    for item in items:
        if not isinstance(item, dict):
            continue
        theme = _clean_label(item.get("top_theme", ""), "")
        field = _clean_label(item.get("research_field", ""), "")
        family = _clean_label(item.get("method_family", ""), "")
        design = _clean_label(item.get("method_design", ""), "")
        canonical_field = _clean_label(item.get("canonical_research_field", ""), field)
        canonical_family = _clean_label(item.get("canonical_method_family", ""), family)
        canonical_design = _clean_label(item.get("canonical_method_design", ""), design)

        if theme and field:
            fields[_taxonomy_key(theme, field)] = canonical_field
        if theme and field and family:
            families[_taxonomy_key(theme, field, family)] = canonical_family
        if theme and field and family and design:
            designs[_taxonomy_key(theme, field, family, design)] = canonical_design

    return {"fields": fields, "families": families, "designs": designs}


def _taxonomy_anchor_context(records: List[Dict], affected_themes: List[str]) -> List[Dict]:
    affected = {theme.casefold() for theme in affected_themes}
    grouped: Dict[str, Dict[str, Counter]] = {}
    for record in records:
        theme = _clean_label(record.get("top_theme", ""), "")
        if not theme or theme.casefold() not in affected:
            continue
        item = grouped.setdefault(
            theme,
            {
                "research_fields": Counter(),
                "method_families": Counter(),
                "method_designs": Counter(),
            },
        )
        item["research_fields"][_clean_label(record.get("research_field", ""), "")] += 1
        item["method_families"][_clean_label(record.get("method_family", ""), "")] += 1
        item["method_designs"][_clean_label(record.get("method_design", ""), "")] += 1

    context = []
    for theme, counters in sorted(grouped.items(), key=lambda pair: pair[0].lower()):
        context.append(
            {
                "top_theme": theme,
                "research_fields": [x for x, _ in counters["research_fields"].most_common(20) if x],
                "method_families": [x for x, _ in counters["method_families"].most_common(20) if x],
                "method_designs": [x for x, _ in counters["method_designs"].most_common(30) if x],
            }
        )
    return context


def derive_incremental_taxonomy_label_mapping(
    existing_records: List[Dict],
    new_preliminary_records: List[Dict],
    provider: str,
    config,
    original_new_records: List[Dict] | None = None,
) -> Dict[str, Dict[str, str]]:
    """Normalize lower taxonomy labels for new records against fixed anchors.

    Existing records are not rewritten. They are used only as label anchors so
    new papers can attach to established research_field / method_family /
    method_design labels whenever appropriate.
    """
    if not new_preliminary_records:
        return {"fields": {}, "families": {}, "designs": {}}

    affected_themes = sorted(
        {
            _clean_label(record.get("top_theme", ""), "")
            for record in new_preliminary_records
            if _clean_label(record.get("top_theme", ""), "")
        },
        key=str.lower,
    )
    rows = _build_count_rows(new_preliminary_records)
    if not rows:
        return {"fields": {}, "families": {}, "designs": {}}

    prompt = (
        "You are incrementally normalizing taxonomy labels for new papers.\n"
        "Existing labels are fixed anchors. Do not rename existing top_theme labels or existing lower-level labels.\n"
        "For each new row, map research_field, method_family, and method_design to an existing anchor when genuinely the same; otherwise create a concise new label.\n"
        "Return STRICT JSON with schema:\n"
        "{\n"
        '  "items": [\n'
        "    {\n"
        '      "top_theme": "original top theme",\n'
        '      "research_field": "original research field",\n'
        '      "method_family": "original method family",\n'
        '      "method_design": "original method design",\n'
        '      "canonical_research_field": "...",\n'
        '      "canonical_method_family": "...",\n'
        '      "canonical_method_design": "..."\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Every input row must appear exactly once.\n"
        "- Preserve top_theme exactly.\n"
        "- Prefer existing anchor labels over near-duplicate new labels.\n"
        "- canonical_method_family must be broad and mainstream; if no existing anchor fits, use one allowed family.\n"
        f"- Allowed method families: {json.dumps(MAINSTREAM_METHOD_FAMILIES, ensure_ascii=False)}.\n"
        "- canonical_method_design should be concise and reusable, not a long paper-specific sentence.\n"
        f"Existing anchor context:\n{json.dumps(_taxonomy_anchor_context(existing_records, affected_themes), ensure_ascii=False)}\n"
        f"New rows with counts:\n{json.dumps(rows, ensure_ascii=False)}"
    )

    try:
        payload = query_json(
            prompt=prompt,
            provider=provider,
            config=config,
            system_prompt="Return exactly one JSON object mapping new taxonomy labels to fixed existing anchors.",
        )
    except Exception:
        return {"fields": {}, "families": {}, "designs": {}}

    fields: Dict[str, str] = {}
    families: Dict[str, str] = {}
    designs: Dict[str, str] = {}
    expected_rows = {
        _taxonomy_key(row["top_theme"], row["research_field"], row["method_family"], row["method_design"])
        for row in rows
    }
    original_keys_by_preliminary_key: Dict[str, List[Tuple[str, str, str]]] = {}
    if original_new_records:
        for original, preliminary in zip(original_new_records, new_preliminary_records):
            preliminary_key = _taxonomy_key(
                preliminary.get("top_theme", ""),
                preliminary.get("research_field", ""),
                preliminary.get("method_family", ""),
                preliminary.get("method_design", ""),
            )
            original_keys_by_preliminary_key.setdefault(preliminary_key, []).append(
                (
                    _clean_label(original.get("research_field", ""), "general field"),
                    _clean_label(original.get("method_family", ""), "general method"),
                    _clean_label(original.get("method_design", ""), original.get("core_technique", "") or "general design"),
                )
            )

    items = payload.get("items", [])
    if not isinstance(items, list):
        return {"fields": {}, "families": {}, "designs": {}}

    for item in items:
        if not isinstance(item, dict):
            continue
        theme = _clean_label(item.get("top_theme", ""), "")
        field = _clean_label(item.get("research_field", ""), "")
        family = _clean_label(item.get("method_family", ""), "")
        design = _clean_label(item.get("method_design", ""), "")
        row_key = _taxonomy_key(theme, field, family, design)
        if row_key not in expected_rows:
            continue

        canonical_field = _clean_label(item.get("canonical_research_field", ""), field)
        canonical_family = _clean_label(item.get("canonical_method_family", ""), family)
        canonical_design = _clean_label(item.get("canonical_method_design", ""), design)

        fields[_taxonomy_key(theme, field)] = canonical_field
        families[_taxonomy_key(theme, field, family)] = canonical_family
        designs[_taxonomy_key(theme, field, family, design)] = canonical_design
        for raw_field, raw_family, raw_design in original_keys_by_preliminary_key.get(row_key, []):
            fields[_taxonomy_key(theme, raw_field)] = canonical_field
            families[_taxonomy_key(theme, raw_field, raw_family)] = canonical_family
            designs[_taxonomy_key(theme, raw_field, raw_family, raw_design)] = canonical_design

    return {"fields": fields, "families": families, "designs": designs}


def enrich_records_with_taxonomy(
    records: List[Dict],
    theme_mapping: Dict[str, str],
    label_mapping: Dict[str, Dict[str, str]] | None = None,
) -> List[Dict]:
    label_mapping = label_mapping or {"fields": {}, "families": {}, "designs": {}}
    enriched: List[Dict] = []
    for record in records:
        topic_candidate = _clean_label(record.get("research_topic", ""), "other ai research")
        top_theme = theme_mapping.get(topic_candidate, topic_candidate)
        field = _clean_label(record.get("research_field", ""), "general field")
        family = _clean_label(record.get("method_family", ""), "general method")
        design = _clean_label(record.get("method_design", ""), record.get("core_technique", "") or "general design")
        scenario = _clean_label(record.get("application_scenario", ""), "general scenario")

        canonical_field = label_mapping.get("fields", {}).get(_taxonomy_key(top_theme, field), field)
        canonical_family = label_mapping.get("families", {}).get(_taxonomy_key(top_theme, field, family), family)
        canonical_design = label_mapping.get("designs", {}).get(_taxonomy_key(top_theme, field, family, design), design)
        canonical_family = _canonicalize_method_family(
            canonical_family,
            method_type=record.get("method_type", ""),
            core_technique=record.get("core_technique", ""),
        )

        updated = dict(record)
        updated["topic_candidate"] = topic_candidate
        updated["top_theme"] = top_theme
        updated["research_field"] = canonical_field
        updated["method_family"] = canonical_family
        updated["method_design"] = canonical_design
        updated["application_scenario"] = scenario
        updated["taxonomy_path"] = [top_theme, canonical_field, canonical_family, canonical_design, updated.get("title", "")]
        enriched.append(updated)
    return enriched


def build_taxonomy_tree(records: List[Dict]) -> Dict:
    root = {
        "id": "root",
        "label": "论文分类树",
        "kind": "root",
        "paper_count": len(records),
        "children": [],
    }
    theme_map: Dict[str, Dict] = {}

    def get_child(parent_children: List[Dict], key: str, kind: str, label: str) -> Dict:
        for child in parent_children:
            if child["id"] == key:
                return child
        node = {"id": key, "label": label, "kind": kind, "paper_count": 0, "children": []}
        parent_children.append(node)
        return node

    sorted_records = sorted(
        records,
        key=lambda item: (
            str(item.get("top_theme", "")),
            str(item.get("research_field", "")),
            str(item.get("method_family", "")),
            str(item.get("method_design", "")),
            str(item.get("title", "")),
        ),
    )

    for record in sorted_records:
        theme = _clean_label(record.get("top_theme", ""), "other ai research")
        field = _clean_label(record.get("research_field", ""), "general field")
        family = _clean_label(record.get("method_family", ""), "general method")
        design = _clean_label(record.get("method_design", ""), "general design")

        theme_node = get_child(root["children"], f"theme:{_slugify(theme)}", "theme", theme)
        field_node = get_child(theme_node["children"], f"field:{_slugify(theme)}:{_slugify(field)}", "field", field)
        family_node = get_child(
            field_node["children"],
            f"family:{_slugify(theme)}:{_slugify(field)}:{_slugify(family)}",
            "method_family",
            family,
        )
        design_node = get_child(
            family_node["children"],
            f"design:{_slugify(theme)}:{_slugify(field)}:{_slugify(family)}:{_slugify(design)}",
            "method_design",
            design,
        )

        paper_node = {
            "id": f"paper:{record['paper_id']}",
            "label": record.get("title", record["paper_id"]),
            "kind": "paper",
            "paper_count": 1,
            "paper_id": record.get("paper_id", ""),
            "year": _safe_int(record.get("year")),
            "title": record.get("title", ""),
            "abstract": record.get("abstract", ""),
            "url": record.get("url", ""),
            "top_theme": theme,
            "research_field": field,
            "method_family": family,
            "method_design": design,
            "application_scenario": record.get("application_scenario", ""),
            "task": record.get("task", ""),
            "domain": record.get("domain", ""),
            "method_type": record.get("method_type", ""),
            "core_technique": record.get("core_technique", ""),
            "datasets": record.get("dataset", []),
            "source_file": record.get("source_file", ""),
        }
        design_node["children"].append(paper_node)

    def finalize_counts(node: Dict) -> int:
        if node["kind"] == "paper":
            return 1
        total = 0
        for child in node.get("children", []):
            total += finalize_counts(child)
        node["paper_count"] = total
        node["children"].sort(key=lambda item: (item["kind"] != "paper", item["label"].lower()))
        return total

    finalize_counts(root)
    return root


def _add_node(graph: nx.Graph, node_id: str, label: str, kind: str, **meta):
    if graph.has_node(node_id):
        return
    graph.add_node(node_id, label=label, kind=kind, **meta)


def build_knowledge_graph(records: List[Dict]) -> nx.Graph:
    graph = nx.Graph()

    for record in records:
        theme = record["top_theme"]
        field = record["research_field"]
        family = record["method_family"]
        design = record["method_design"]
        paper_id = record["paper_id"]

        theme_id = f"theme:{_slugify(theme)}"
        field_id = f"field:{_slugify(theme)}:{_slugify(field)}"
        family_id = f"family:{_slugify(family)}"
        design_id = f"design:{_slugify(family)}:{_slugify(design)}"
        paper_entry = {
            "paper_id": paper_id,
            "year": _safe_int(record.get("year")),
            "title": record.get("title", ""),
            "abstract": record.get("abstract", ""),
            "url": record.get("url", ""),
            "top_theme": theme,
            "research_field": field,
            "method_family": family,
            "method_design": design,
            "application_scenario": record.get("application_scenario", ""),
            "task": record.get("task", ""),
            "domain": record.get("domain", ""),
            "method_type": record.get("method_type", ""),
            "core_technique": record.get("core_technique", ""),
            "datasets": record.get("dataset", []),
            "source_file": record.get("source_file", ""),
        }

        _add_node(graph, theme_id, theme, "theme", paper_count=0)
        _add_node(graph, field_id, field, "field", paper_count=0, top_theme=theme)
        _add_node(
            graph,
            family_id,
            family,
            "method_family",
            paper_count=0,
            top_themes=[],
            research_fields=[],
            papers=[],
        )
        _add_node(
            graph,
            design_id,
            design,
            "method_design",
            paper_count=0,
            method_family=family,
            papers=[],
            top_themes=[],
            research_fields=[],
        )

        for ancestor_id in [theme_id, field_id, family_id, design_id]:
            graph.nodes[ancestor_id]["paper_count"] = _safe_int(graph.nodes[ancestor_id].get("paper_count")) + 1

        for node_id in [family_id, design_id]:
            top_themes = graph.nodes[node_id].setdefault("top_themes", [])
            research_fields = graph.nodes[node_id].setdefault("research_fields", [])
            if theme not in top_themes:
                top_themes.append(theme)
            if field not in research_fields:
                research_fields.append(field)

        graph.nodes[family_id].setdefault("papers", []).append(paper_entry)
        graph.nodes[design_id].setdefault("papers", []).append(paper_entry)

        hierarchy_edges = [
            (theme_id, field_id, "theme_to_field"),
            (field_id, family_id, "field_to_family"),
            (family_id, design_id, "family_to_design"),
        ]
        for src, dst, relation in hierarchy_edges:
            graph.add_edge(src, dst, relation=relation, edge_kind="hierarchy", weight=1, relations=[relation])

    for _, attrs in graph.nodes(data=True):
        if attrs.get("kind") in {"method_family", "method_design"}:
            attrs["papers"] = sorted(
                attrs.get("papers", []),
                key=lambda item: (item.get("year", 0), str(item.get("paper_id", ""))),
                reverse=True,
            )
        if "top_themes" in attrs:
            attrs["top_themes"] = sorted(attrs["top_themes"])
        if "research_fields" in attrs:
            attrs["research_fields"] = sorted(attrs["research_fields"])

    return graph


def _paper_entry(record: Dict) -> Dict:
    return {
        "paper_id": record.get("paper_id", ""),
        "year": _safe_int(record.get("year")),
        "title": record.get("title", ""),
        "abstract": record.get("abstract", ""),
        "url": record.get("url", ""),
        "top_theme": record.get("top_theme", ""),
        "research_field": record.get("research_field", ""),
        "method_family": record.get("method_family", ""),
        "method_design": record.get("method_design", ""),
        "application_scenario": record.get("application_scenario", ""),
        "task": record.get("task", ""),
        "domain": record.get("domain", ""),
        "method_type": record.get("method_type", ""),
        "core_technique": record.get("core_technique", ""),
        "datasets": record.get("dataset", []),
        "source_file": record.get("source_file", ""),
    }


def _append_unique(items: List[str], value: str):
    if value and value not in items:
        items.append(value)


def build_method_relation_graph(records: List[Dict]) -> nx.Graph:
    graph = nx.Graph()
    method_records: Dict[str, List[Dict]] = {}

    for record in records:
        family = _clean_label(record.get("method_family", ""), "Other Mainstream Methods")
        field = _clean_label(record.get("research_field", ""), "general field")
        theme = _clean_label(record.get("top_theme", ""), "other ai research")
        design = _clean_label(record.get("method_design", ""), "general design")
        scenario = _clean_label(record.get("application_scenario", ""), "general scenario")
        method_id = f"method:{_slugify(family)}"
        field_id = f"field:{_slugify(field)}"
        paper = _paper_entry(record)

        _add_node(
            graph,
            method_id,
            family,
            "method_family",
            paper_count=0,
            top_themes=[],
            research_fields=[],
            method_designs=[],
            application_scenarios=[],
            papers=[],
        )
        _add_node(
            graph,
            field_id,
            field,
            "field",
            paper_count=0,
            methods=[],
            top_themes=[],
            papers=[],
        )

        method_node = graph.nodes[method_id]
        field_node = graph.nodes[field_id]
        method_node["paper_count"] = _safe_int(method_node.get("paper_count")) + 1
        field_node["paper_count"] = _safe_int(field_node.get("paper_count")) + 1
        method_node["papers"].append(paper)
        field_node["papers"].append(paper)
        _append_unique(method_node["top_themes"], theme)
        _append_unique(method_node["research_fields"], field)
        _append_unique(method_node["method_designs"], design)
        _append_unique(method_node["application_scenarios"], scenario)
        _append_unique(field_node["methods"], family)
        _append_unique(field_node["top_themes"], theme)

        if graph.has_edge(method_id, field_id):
            graph[method_id][field_id]["weight"] += 1
        else:
            graph.add_edge(
                method_id,
                field_id,
                relation="method_used_in_field",
                edge_kind="method_field",
                weight=1,
                relations=["method_used_in_field"],
            )

        method_records.setdefault(family, []).append(record)

    families = sorted(method_records)
    for i, left_family in enumerate(families):
        for right_family in families[i + 1 :]:
            left_records = method_records[left_family]
            right_records = method_records[right_family]
            left_fields = {r.get("research_field", "") for r in left_records}
            right_fields = {r.get("research_field", "") for r in right_records}
            left_themes = {r.get("top_theme", "") for r in left_records}
            right_themes = {r.get("top_theme", "") for r in right_records}
            left_scenarios = {r.get("application_scenario", "") for r in left_records}
            right_scenarios = {r.get("application_scenario", "") for r in right_records}

            shared_fields = sorted(x for x in left_fields.intersection(right_fields) if x)
            shared_themes = sorted(x for x in left_themes.intersection(right_themes) if x)
            shared_scenarios = sorted(x for x in left_scenarios.intersection(right_scenarios) if x and x != "general scenario")

            relations: List[str] = []
            if shared_fields:
                relations.append("shared_research_field")
            if shared_scenarios:
                relations.append("shared_application_scenario")
            if shared_themes:
                relations.append("same_top_theme")
            if not relations:
                continue

            left_id = f"method:{_slugify(left_family)}"
            right_id = f"method:{_slugify(right_family)}"
            weight = len(shared_fields) * 3 + len(shared_scenarios) * 2 + len(shared_themes)
            graph.add_edge(
                left_id,
                right_id,
                relation=" | ".join(relations),
                edge_kind="method_association",
                weight=max(weight, 1),
                relations=relations,
                shared_fields=shared_fields,
                shared_scenarios=shared_scenarios,
                shared_themes=shared_themes,
            )

    for _, attrs in graph.nodes(data=True):
        for key in ["top_themes", "research_fields", "method_designs", "application_scenarios", "methods"]:
            if key in attrs:
                attrs[key] = sorted(attrs[key])
        if "papers" in attrs:
            attrs["papers"] = sorted(
                attrs["papers"],
                key=lambda item: (item.get("year", 0), str(item.get("paper_id", ""))),
                reverse=True,
            )

    return graph


def graph_to_vis_data(graph: nx.Graph) -> Dict:
    color_map = {
        "theme": "#0b6e4f",
        "field": "#1f8a70",
        "method_family": "#d17b0f",
        "method_design": "#b24c63",
        "paper": "#355070",
    }
    size_map = {
        "theme": 34,
        "field": 28,
        "method_family": 24,
        "method_design": 20,
        "paper": 16,
    }

    nodes = []
    for node_id, attrs in graph.nodes(data=True):
        kind = attrs.get("kind", "unknown")
        nodes.append(
            {
                "id": node_id,
                "label": attrs.get("label", node_id),
                "title": f"{kind}: {attrs.get('label', node_id)}",
                "group": kind,
                "color": color_map.get(kind, "#666666"),
                "value": size_map.get(kind, 18) + min(_safe_int(attrs.get("paper_count", 0)), 12),
                "meta": dict(attrs),
            }
        )

    edges = []
    for src, dst, attrs in graph.edges(data=True):
        edge_kind = attrs.get("edge_kind", "hierarchy")
        edges.append(
            {
                "from": src,
                "to": dst,
                "title": attrs.get("relation", ""),
                "label": "" if edge_kind == "hierarchy" else str(len(attrs.get("relations", []))),
                "color": {"color": "#94a3b8" if edge_kind == "hierarchy" else "#d97706"},
                "width": 1.5 if edge_kind == "hierarchy" else 2.8,
                "dashes": edge_kind == "association",
                "smooth": {"enabled": True, "type": "dynamic"},
                "meta": {
                    "edge_kind": edge_kind,
                    "relation": attrs.get("relation", ""),
                    "relations": attrs.get("relations", []),
                    "weight": attrs.get("weight", 1),
                    "shared_fields": attrs.get("shared_fields", []),
                    "shared_scenarios": attrs.get("shared_scenarios", []),
                    "shared_themes": attrs.get("shared_themes", []),
                },
            }
        )
    return {"nodes": nodes, "edges": edges}


def build_outputs(records: List[Dict], provider: str, config) -> Tuple[List[Dict], Dict, Dict, Dict]:
    theme_mapping = derive_top_theme_mapping(records, provider=provider, config=config)
    preliminary_records = enrich_records_with_taxonomy(records, theme_mapping=theme_mapping)
    label_mapping = derive_taxonomy_label_mapping(preliminary_records, provider=provider, config=config)
    enriched_records = enrich_records_with_taxonomy(
        records,
        theme_mapping=theme_mapping,
        label_mapping=label_mapping,
    )
    taxonomy_tree = build_taxonomy_tree(enriched_records)
    graph = build_knowledge_graph(enriched_records)
    vis_graph = graph_to_vis_data(graph)
    method_graph = build_method_relation_graph(enriched_records)
    method_vis_graph = graph_to_vis_data(method_graph)
    return enriched_records, taxonomy_tree, vis_graph, method_vis_graph


def build_outputs_from_enriched(records: List[Dict]) -> Tuple[Dict, Dict, Dict]:
    taxonomy_tree = build_taxonomy_tree(records)
    graph = build_knowledge_graph(records)
    vis_graph = graph_to_vis_data(graph)
    method_graph = build_method_relation_graph(records)
    method_vis_graph = graph_to_vis_data(method_graph)
    return taxonomy_tree, vis_graph, method_vis_graph


def build_incremental_outputs(
    existing_records: List[Dict],
    new_records: List[Dict],
    provider: str,
    config,
) -> Tuple[List[Dict], Dict, Dict, Dict, List[Dict], Dict]:
    theme_mapping = derive_incremental_top_theme_mapping(
        existing_records=existing_records,
        new_records=new_records,
        provider=provider,
        config=config,
    )
    preliminary_new_records = enrich_records_with_taxonomy(new_records, theme_mapping=theme_mapping)
    label_mapping = derive_incremental_taxonomy_label_mapping(
        existing_records=existing_records,
        new_preliminary_records=preliminary_new_records,
        provider=provider,
        config=config,
        original_new_records=new_records,
    )
    enriched_new_records = enrich_records_with_taxonomy(
        new_records,
        theme_mapping=theme_mapping,
        label_mapping=label_mapping,
    )
    combined_records = list(existing_records) + enriched_new_records
    taxonomy_tree, vis_graph, method_vis_graph = build_outputs_from_enriched(combined_records)
    meta = {
        "new_paper_ids": [record.get("paper_id", "") for record in enriched_new_records],
        "affected_top_themes": sorted({record.get("top_theme", "") for record in enriched_new_records if record.get("top_theme")}),
        "theme_mapping": theme_mapping,
    }
    return combined_records, taxonomy_tree, vis_graph, method_vis_graph, enriched_new_records, meta
