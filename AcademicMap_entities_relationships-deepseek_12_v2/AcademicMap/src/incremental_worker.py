from __future__ import annotations

import argparse
from pathlib import Path

from src.incremental_jobs import IncrementalWorker


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="AcademicMap incremental background worker")
    parser.add_argument("--project-root", default=str(project_root), help="deepseek_4 project root")
    parser.add_argument("--runtime-root", default=str(project_root / "runtime"), help="Job database and release root")
    parser.add_argument(
        "--bundle-path",
        default=str(project_root / "AcademicMap" / "outputs" / "unified_academic_map_bundle.json"),
        help="Existing bundle used to bootstrap the first release",
    )
    parser.add_argument("--poll-seconds", type=float, default=2.0, help="Queue polling interval")
    parser.add_argument("--once", action="store_true", help="Process at most one available action then exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    worker = IncrementalWorker(
        Path(args.project_root),
        Path(args.runtime_root),
        Path(args.bundle_path),
        poll_seconds=max(args.poll_seconds, 0.25),
    )
    worker.run_forever(once=args.once)


if __name__ == "__main__":
    main()
