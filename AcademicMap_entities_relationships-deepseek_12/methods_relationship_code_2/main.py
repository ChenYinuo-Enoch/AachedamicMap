import json
import sys
from collections.abc import Iterable
from pathlib import Path

import entities_synonym
import frontend_bundle
import single


PAPERS_FILE = "30.txt"
OUTPUT_ROOT = "new"


def merge_subdir_progress_to_root(
    output_root: Path,
    expected_subdirs: Iterable[int | str] | None = None,
) -> Path | None:
    """Merge per-paper progress.json files into output_root/progress.json."""
    candidates: list[tuple[int, str, Path]] = []

    if expected_subdirs is None:
        children = [p for p in output_root.iterdir() if p.is_dir()]
    else:
        children = [output_root / str(name) for name in expected_subdirs]

    for child in children:
        if not child.is_dir():
            print(f"Warning: expected output subdir missing, skipped: {child}", flush=True)
            continue
        progress_path = child / "progress.json"
        if not progress_path.is_file():
            print(f"Warning: expected progress.json missing, skipped: {progress_path}", flush=True)
            continue
        key = int(child.name) if child.name.isdigit() else 10**12
        candidates.append((key, child.name, progress_path))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1]))
    merged: dict = {"completed_indices": [], "all_keywords": {}, "all_relationships": []}
    seen_completed: set[int] = set()

    for _, child_name, progress_path in candidates:
        with open(progress_path, encoding="utf-8") as f:
            data = json.load(f)

        merged["all_relationships"].extend(data.get("all_relationships") or [])

        for key, value in (data.get("all_keywords") or {}).items():
            if key in merged["all_keywords"]:
                print(
                    f"Warning: duplicate all_keywords key {key!r} from subdir {child_name}; later value overwrites earlier value",
                    flush=True,
                )
            merged["all_keywords"][key] = value

        for idx in data.get("completed_indices") or []:
            completed = int(idx) if not isinstance(idx, int) else idx
            seen_completed.add(completed)

    merged["completed_indices"] = sorted(seen_completed)
    merged["all_keywords"] = {
        str(key): merged["all_keywords"][str(key)]
        for key in sorted(int(x) for x in merged["all_keywords"])
    }

    out_path = output_root / "progress.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    return out_path


def main() -> None:
    if not Path(PAPERS_FILE).is_file():
        print(f"Error: input file not found: {PAPERS_FILE}")
        sys.exit(1)

    papers = single.parse_papers(PAPERS_FILE)
    if not papers:
        print("Error: no papers parsed from input file")
        sys.exit(1)

    total = len(papers)
    print(f"Parsed {total} papers; writing per-paper outputs to {OUTPUT_ROOT}/1 ... {OUTPUT_ROOT}/{total}\n")

    for i, paper in enumerate(papers, start=1):
        print(f"========== Paper {i}/{total} (source Paper {paper['index']}) ==========")
        paper_run = dict(paper)
        paper_run["run_index"] = i
        single.run_extraction(
            papers_file=PAPERS_FILE,
            output_root=OUTPUT_ROOT,
            run_subdir=i,
            papers_subset=[paper_run],
            clean_run_dir=True,
        )

    base = Path(__file__).parent
    out_root = (base / OUTPUT_ROOT).resolve()
    merged_path = merge_subdir_progress_to_root(out_root, expected_subdirs=range(1, total + 1))
    if not merged_path:
        print(f"\nWarning: no child progress.json files found under {out_root}; skipped Step 2")
        print(f"\nFinished. Output root: {out_root}")
        return

    print(f"\nMerged child progress files into {merged_path}")
    print(f"\n========== Step 2: global synonym normalization ({merged_path.name}) ==========")
    entities_synonym.run_entities_synonym(merged_path)

    print(f"\n========== Step 3: frontend bundle ({out_root.name}) ==========")
    frontend_bundle.export_frontend_bundle(out_root)

    print(f"\nFinished {total} papers. Output root: {out_root}")


if __name__ == "__main__":
    main()
