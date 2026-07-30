from __future__ import annotations

from pathlib import Path

from src.incremental_jobs import ReleaseManager


def create_release_manager(
    *, project_root: str | Path, runtime_root: str | Path, bundle_path: str | Path
) -> ReleaseManager:
    manager = ReleaseManager(
        Path(project_root).resolve(), Path(runtime_root).resolve(), Path(bundle_path).resolve()
    )
    manager.bootstrap()
    manager.recover_publish()
    return manager
