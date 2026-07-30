from __future__ import annotations

import argparse
import os
from pathlib import Path

from flask import Flask

from src.routes.admin import register_admin_routes
from src.routes.public import register_public_routes
from src.services.release_service import create_release_manager


def create_app(
    bundle_path: str,
    *,
    project_root: str | Path | None = None,
    runtime_root: str | Path | None = None,
    admin_token: str | None = None,
) -> Flask:
    academic_root = Path(__file__).resolve().parents[1]
    project = Path(project_root or academic_root.parent).resolve()
    runtime = Path(runtime_root or project / "runtime").resolve()
    bundle = Path(bundle_path)
    if not bundle.is_absolute():
        bundle = (academic_root / bundle).resolve()
    app = Flask(
        __name__,
        template_folder=str(academic_root / "templates"),
        static_folder=str(academic_root / "static"),
    )
    manager = create_release_manager(
        project_root=project,
        runtime_root=runtime,
        bundle_path=bundle,
    )
    configured_admin_token = (
        admin_token if admin_token is not None else os.environ.get("ACADEMICMAP_ADMIN_TOKEN", "")
    )
    max_upload_mb = max(1, int(os.environ.get("ACADEMICMAP_MAX_UPLOAD_MB", "100")))
    max_upload_files = max(1, int(os.environ.get("ACADEMICMAP_MAX_UPLOAD_FILES", "20")))
    app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024
    register_public_routes(app, manager)
    register_admin_routes(
        app,
        manager,
        configured_admin_token=configured_admin_token,
        max_upload_mb=max_upload_mb,
        max_upload_files=max_upload_files,
    )
    return app


def parse_args(argv: list[str] | None = None):
    project_root = Path(__file__).resolve().parents[2]
    academic_root = project_root / "AcademicMap"
    parser = argparse.ArgumentParser(description="AcademicMap V2 offline result viewer")
    parser.add_argument(
        "--bundle-path",
        default=str(academic_root / "outputs" / "academic_map_bundle.json"),
        help="Viewer bundle JSON path",
    )
    parser.add_argument("--project-root", default=str(project_root), help="AcademicMap V2 project root")
    parser.add_argument("--runtime-root", default=str(project_root / "runtime"), help="Incremental job runtime root")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=7860, help="Bind port")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    app = create_app(
        bundle_path=args.bundle_path,
        project_root=args.project_root,
        runtime_root=args.runtime_root,
    )
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
