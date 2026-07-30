from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACADEMIC = ROOT / "AcademicMap"


def test_web_uses_only_pinned_local_assets() -> None:
    html = (ACADEMIC / "templates" / "index.html").read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "/static/vendor/vis-network-9.1.9.min.js" in html
    assert "/static/vendor/lucide-0.468.0.min.js" in html
    assert "/static/js/graph.js" in html
    assert "entityStateFilter" in html
    for relative in (
        "static/vendor/vis-network-9.1.9.min.js",
        "static/vendor/lucide-0.468.0.min.js",
        "static/css/app.css",
        "static/js/graph.js",
        "static/js/taxonomy.js",
        "static/js/papers.js",
        "static/js/jobs.js",
    ):
        assert (ACADEMIC / relative).is_file(), relative
