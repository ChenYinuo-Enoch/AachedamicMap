# AcademicMap V2 Optimization Report

| Problem | Original | V2 implementation | Main files | Verification | Remaining limitation |
|---|---|---|---|---|---|
| Credentials | File/config credential reading | Environment-name config, fail-closed settings, scanner, rotation notice | `settings.py`, `tools/secret_scan.py` | scanner clean | public history needs separate coordinated rewrite |
| Prompt drift | Duplicate prompt/stale hash | one canonical loader and refreshed manifest | `shared/resource_loader.py`, `ONTOLOGY_CHANGE_MANIFEST.json` | prompt tests | ontology changes still require manifest update |
| Candidate retrieval | One-way/global behavior | mutual top-k and dedup metrics | `entity_resolution/candidates.py`, `precision_first_v2.yaml` | retrieval tests | live recall needs credentials |
| Unsafe SAME | LLM/cache merge | review-only LLM SAME plus name/profile/head/contradiction gates | `entity_resolution/canonicalization.py` | precision 1.0, false merges 0 | recall 0.95 is monitored |
| Merge closure | oversized/conflicting components | direct-to-canonical, size 5, existing-ID conflict block | canonicalization | component/conflict tests | human review remains |
| Historical mistakes | no persistent negatives | verified V1 types and normalized-name DIFFERENT decisions | `approved_entity_decisions.yaml`, benchmark | four regressions | rebuild required to undo publication |
| Relation evidence | loose substring/location | exact same-field/sentence character spans, legacy quarantine | `validation.py`, `bundle.py` | evidence tests | old evidence must migrate |
| Entity visibility | mixed isolation/review | four explicit entity states | `bundle.py` | state tests | input completeness affects state |
| Focal method | pronoun entities | conservative introduction and coreference | `focal_method.py` | coreference tests | deliberately conservative |
| Community | silent degradation | full fail-fast and no silent fallback | `community.py`, `pipeline.py` | dependency/fallback tests | runtime packages required |
| Publication | structural checks only | semantic gate in report/Bundle and admin API | `pipeline.py`, `routes/admin.py` | gate/API tests | benchmark defines current assurance |
| Web | 1,800-line inline/CDN app | 82-line factory, route/service modules, offline assets | `AcademicMap/src`, `templates`, `static` | smoke/offline/auth tests | vendor JS remains third-party |
| Reproducibility | mixed component names | exact V2 versions and manifest fingerprint | `VERSION.json`, `versioning.py`, `pyproject.toml` | manifest test | commit recorded at run time |

The deterministic replay uses zero HTTP requests and reports zero duplicate pair requests and zero silent fallback. Live LLM validation was not run because no required environment credential was present.
