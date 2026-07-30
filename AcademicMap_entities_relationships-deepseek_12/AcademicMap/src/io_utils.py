import json
import re
from pathlib import Path
from typing import Dict, List


def infer_year_from_name(file_path: Path, default_year: int) -> int:
    match = re.search(r"(20\d{2})", file_path.name)
    if match:
        return int(match.group(1))
    return default_year


def _clean_text(value: str) -> str:
    value = value.replace("\u00a0", " ").strip()
    value = re.sub(r"\s+", " ", value)
    if value.endswith("Show more"):
        value = value[: -len("Show more")].strip()
    return value


def parse_txt_papers(file_path: Path, default_year: int, strict: bool = False) -> List[Dict]:
    content = file_path.read_text(encoding="utf-8")
    year = infer_year_from_name(file_path, default_year)

    starts = list(re.finditer(r"(?m)^Paper\s+(\d+)\s*$", content))
    if strict and not starts:
        raise ValueError(f"TXT contains no 'Paper N' records: {file_path.name}")
    papers: List[Dict] = []
    for idx, match in enumerate(starts):
        start = match.start()
        end = starts[idx + 1].start() if idx + 1 < len(starts) else len(content)
        block = content[start:end]

        paper_no = int(match.group(1))
        title_match = re.search(r"(?m)^Title:\s*(.*)$", block)
        abstract_match = re.search(
            r"(?ms)^Abstract:\s*(.*?)(?:^URL:|^PDF:|\Z)",
            block,
        )
        url_match = re.search(r"(?m)^(?:PDF|URL):\s*(.*)$", block)

        if not title_match or not abstract_match:
            if strict:
                raise ValueError(
                    f"Paper {paper_no} in {file_path.name} must contain Title and Abstract"
                )
            continue

        title = _clean_text(title_match.group(1))
        abstract = _clean_text(abstract_match.group(1))
        if strict and (not title or not abstract):
            raise ValueError(
                f"Paper {paper_no} in {file_path.name} has an empty title or abstract"
            )

        paper_id = f"{file_path.stem}_paper_{paper_no:03d}"
        papers.append(
            {
                "paper_id": paper_id,
                "year": year,
                "title": title,
                "abstract": abstract,
                "url": _clean_text(url_match.group(1)) if url_match else "",
                "source_file": file_path.name,
            }
        )

    return papers


def parse_json_papers(file_path: Path, default_year: int, strict: bool = False) -> List[Dict]:
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"JSON must be a list: {file_path}")

    inferred_year = infer_year_from_name(file_path, default_year)
    papers: List[Dict] = []
    for i, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            if strict:
                raise ValueError(f"JSON item {i} must be an object: {file_path.name}")
            continue
        title = _clean_text(str(item.get("title", "")))
        abstract = _clean_text(str(item.get("abstract", "")))
        if not title or not abstract:
            if strict:
                raise ValueError(
                    f"JSON item {i} must contain a non-empty title and abstract: {file_path.name}"
                )
            continue

        item_id = str(item.get("id") or f"{file_path.stem}_paper_{i:03d}")
        year = int(item.get("year") or inferred_year)
        url = str(item.get("url") or item.get("pdf") or "").strip()

        papers.append(
            {
                "paper_id": item_id,
                "year": year,
                "title": title,
                "abstract": abstract,
                "url": url,
                "source_file": file_path.name,
            }
        )

    return papers


def load_raw_papers(
    raw_dir: str,
    default_year: int,
    *,
    deduplicate: bool = True,
    strict: bool = False,
) -> List[Dict]:
    root = Path(raw_dir)
    if not root.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    all_papers: List[Dict] = []
    for path in sorted(root.iterdir()):
        if path.suffix.lower() == ".txt":
            all_papers.extend(parse_txt_papers(path, default_year, strict=strict))
        elif path.suffix.lower() == ".json":
            all_papers.extend(parse_json_papers(path, default_year, strict=strict))

    # 去重，后出现的同 ID 覆盖先出现
    if not deduplicate:
        return all_papers
    dedup: Dict[str, Dict] = {item["paper_id"]: item for item in all_papers}
    return list(dedup.values())
