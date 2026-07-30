import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict

from src.analyzer import build_dataframe, plot_trends, save_research_database_csv
from src.extractor import (
    OllamaConfig,
    OpenAIConfig,
    extract_structured_records,
    format_token_usage,
    metrics_delta,
    metrics_snapshot,
)
from src.io_utils import load_raw_papers
from src.taxonomy_builder import build_outputs


def load_existing_records(processed_path: str) -> Dict[str, Dict]:
    path = Path(processed_path)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return {}
    return {item.get("paper_id", ""): item for item in payload if isinstance(item, dict) and item.get("paper_id")}


def save_json(payload, output_path: str):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_metrics_json(payload, output_path: str):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp_path, path)


def load_llm_config(config_path: str) -> Dict:
    path = Path(config_path)
    if not path.exists():
        return {}

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"LLM config must be a JSON object: {config_path}")
    return payload


def load_api_key_settings(api_key_file: str) -> Dict[str, str]:
    if not api_key_file or not api_key_file.strip():
        return {"api_key": "", "base_url": ""}
    path = Path(api_key_file)
    if not path.exists() or path.is_dir():
        return {"api_key": "", "base_url": ""}
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return {"api_key": "", "base_url": ""}

    if "=" not in content:
        return {"api_key": content, "base_url": ""}

    kv: Dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        kv[key.strip()] = value.strip()

    return {
        "api_key": kv.get("OPENAI_API_KEY", "") or kv.get("API_KEY", ""),
        "base_url": kv.get("OPENAI_BASE_URL", ""),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="AcademicMap offline builder")
    parser.add_argument("--raw-dir", default="data/raw", help="Raw paper files directory")
    parser.add_argument("--processed-path", default="data/processed/structured_output.json", help="Structured JSON output")
    parser.add_argument("--taxonomy-path", default="outputs/paper_taxonomy_tree.json", help="Taxonomy tree JSON output")
    parser.add_argument("--graph-path", default="outputs/knowledge_graph.json", help="Knowledge graph JSON output")
    parser.add_argument("--bundle-path", default="outputs/academic_map_bundle.json", help="Viewer bundle JSON output")
    parser.add_argument("--csv-path", default="outputs/research_database.csv", help="Research CSV output")
    parser.add_argument("--plot-path", default="outputs/trend_plot.png", help="Trend plot output")
    parser.add_argument("--llm-config", default="llm_config.json", help="LLM config JSON path")
    parser.add_argument("--provider", default="openai", choices=["ollama", "openai"], help="LLM provider")
    parser.add_argument("--model", default="llama3.1", help="Ollama model")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama API base URL")
    parser.add_argument("--openai-model", default="deepseek-v4-pro", help="OpenAI-compatible model name")
    parser.add_argument("--timeout", type=int, default=240, help="Single request timeout in seconds")
    parser.add_argument("--default-year", type=int, default=2025, help="Fallback year if not inferable")
    parser.add_argument("--max-papers", type=int, default=None, help="Debug mode: process first N papers")
    parser.add_argument("--resume", action="store_true", help="Reuse existing structured results when compatible")
    parser.add_argument("--metrics-path", default="", help="Optional AcademicMap stage metrics JSON")
    return parser.parse_args()


def build_runtime_config(args, llm_cfg: Dict):
    provider = str(llm_cfg.get("provider") or args.provider).strip().lower()
    timeout = int(llm_cfg.get("timeout") or args.timeout)

    if provider == "ollama":
        config = OllamaConfig(
            model=str(llm_cfg.get("model") or args.model),
            base_url=str(llm_cfg.get("base_url") or args.ollama_url),
            timeout=timeout,
        )
    else:
        api_key_file = str(llm_cfg.get("api_key_file") or "").strip()
        key_settings = load_api_key_settings(api_key_file)
        api_key = key_settings["api_key"] or str(llm_cfg.get("api_key") or os.getenv("OPENAI_API_KEY") or "").strip()
        base_url = key_settings["base_url"] or str(llm_cfg.get("base_url") or "").strip()
        config = OpenAIConfig(
            model=str(llm_cfg.get("model") or args.openai_model),
            timeout=timeout,
            api_key=api_key or None,
            base_url=base_url or None,
        )
    return provider, config


def main():
    args = parse_args()
    llm_cfg = load_llm_config(args.llm_config)

    papers = load_raw_papers(args.raw_dir, default_year=args.default_year)
    if not papers:
        raise ValueError(f"No valid papers found in {args.raw_dir}")

    papers = sorted(papers, key=lambda x: (x["year"], x["paper_id"]))
    if args.max_papers:
        papers = papers[: args.max_papers]

    existing = load_existing_records(args.processed_path) if args.resume else {}
    provider, config = build_runtime_config(args, llm_cfg)

    metrics_payload = {"status": "running", "stages": []}
    extraction_before = metrics_snapshot()
    extraction_started = time.monotonic()
    extraction_stage = {
        "name": "academic_extraction",
        "status": "running",
        "elapsed_seconds": 0.0,
        "counters": metrics_delta(metrics_snapshot(), extraction_before),
        "details": {"completed_papers": 0, "total_papers": len(papers)},
    }
    metrics_payload["stages"].append(extraction_stage)
    if args.metrics_path:
        save_metrics_json(metrics_payload, args.metrics_path)

    def update_extraction_metrics(completed: int, total: int) -> None:
        extraction_stage["elapsed_seconds"] = round(time.monotonic() - extraction_started, 3)
        extraction_stage["counters"] = metrics_delta(metrics_snapshot(), extraction_before)
        extraction_stage["details"] = {"completed_papers": completed, "total_papers": total}
        if args.metrics_path:
            save_metrics_json(metrics_payload, args.metrics_path)

    records = extract_structured_records(
        papers,
        provider=provider,
        config=config,
        existing=existing,
        progress_callback=update_extraction_metrics,
    )
    extraction_elapsed = time.monotonic() - extraction_started
    extraction_counters = metrics_delta(metrics_snapshot(), extraction_before)
    extraction_stage.update(
        {
            "status": "completed",
            "elapsed_seconds": round(extraction_elapsed, 3),
            "counters": extraction_counters,
        }
    )
    if args.metrics_path:
        save_metrics_json(metrics_payload, args.metrics_path)

    taxonomy_before = metrics_snapshot()
    taxonomy_started = time.monotonic()
    taxonomy_stage = {
        "name": "taxonomy_normalization",
        "status": "running",
        "elapsed_seconds": 0.0,
        "counters": metrics_delta(metrics_snapshot(), taxonomy_before),
    }
    metrics_payload["stages"].append(taxonomy_stage)
    if args.metrics_path:
        save_metrics_json(metrics_payload, args.metrics_path)
    enriched_records, taxonomy_tree, vis_graph, method_vis_graph = build_outputs(records, provider=provider, config=config)
    taxonomy_elapsed = time.monotonic() - taxonomy_started
    taxonomy_counters = metrics_delta(metrics_snapshot(), taxonomy_before)
    taxonomy_stage.update(
        {
            "status": "completed",
            "elapsed_seconds": round(taxonomy_elapsed, 3),
            "counters": taxonomy_counters,
        }
    )
    metrics_payload["status"] = "completed"
    if args.metrics_path:
        save_metrics_json(metrics_payload, args.metrics_path)

    save_json(enriched_records, args.processed_path)
    save_json(taxonomy_tree, args.taxonomy_path)
    save_json(vis_graph, args.graph_path)

    df = build_dataframe(enriched_records)
    Path(args.csv_path).parent.mkdir(parents=True, exist_ok=True)
    save_research_database_csv(df, args.csv_path)
    plot_trends(df, args.plot_path)

    theme_counts = {}
    for item in enriched_records:
        theme = str(item.get("top_theme", "other ai research"))
        theme_counts[theme] = theme_counts.get(theme, 0) + 1

    bundle = {
        "meta": {
            "built_at": datetime.now().isoformat(timespec="seconds"),
            "provider": provider,
            "model": getattr(config, "model", ""),
            "paper_count": len(enriched_records),
            "theme_count": len(theme_counts),
            "themes": sorted(theme_counts.items(), key=lambda pair: (-pair[1], pair[0].lower())),
            "raw_dir": args.raw_dir,
        },
        "graph": vis_graph,
        "method_graph": method_vis_graph,
        "taxonomy_tree": taxonomy_tree,
        "records": enriched_records,
    }
    save_json(bundle, args.bundle_path)

    print("\nBuild finished successfully.")
    print(f"- Provider:         {provider}")
    print(f"- Model:            {getattr(config, 'model', '')}")
    print(f"- Papers processed: {len(enriched_records)}")
    print(f"- Structured JSON:  {args.processed_path}")
    print(f"- Taxonomy JSON:    {args.taxonomy_path}")
    print(f"- Graph JSON:       {args.graph_path}")
    print(f"- Viewer bundle:    {args.bundle_path}")
    print(f"- Research CSV:     {args.csv_path}")
    print(f"- Trend plot:       {args.plot_path}")
    if provider == "openai":
        print(f"- {format_token_usage('LLM tokens')}")


if __name__ == "__main__":
    main()
