"""Static prompt, ontology, and decision-rule resources."""

from pathlib import Path


RESOURCE_DIR = Path(__file__).resolve().parent


def resource_path(name: str) -> Path:
    """Return an absolute path to a packaged static resource."""
    path = RESOURCE_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing relationship-pipeline resource: {path}")
    return path

