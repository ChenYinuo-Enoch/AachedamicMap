# AcademicMap V2 implementation map

This map records the code paths verified before V2 changes. The V1 source
directory is a read-only baseline; every path below is relative to this V2
directory.

| Optimization requirement | Current entry and call chain | Existing tests | V2 files to change | Implementation | Acceptance |
|---|---|---|---|---|---|
| Pipeline publication boundary | `unified_pipeline.py` forwards to `academicmap_pipeline.cli.main`; `_run_pipeline()` calls `run_constraint_outputs()` and `constraint_publication_inputs()` | `test_ablation_alignment.py`, `test_constraints_pipeline.py` | `academicmap_pipeline/constraint_stage.py`, `methods_relationship_code_2/kg_constraints/pipeline.py` | Keep Baseline unchanged; publish Candidate only after V2 semantic gates | Candidate gate failure keeps Baseline as the public view |
| Runtime credentials | `academicmap_pipeline.settings.load_academic_llm_settings()`, `academic_stage.build_academic_runtime_config()`, and `AcademicMap/src/main.py` read `llm_config.json` and legacy key files | timing and pipeline tests use fake keys | `AcademicMap/llm_config.json`, `academicmap_pipeline/settings.py`, `academicmap_pipeline/academic_stage.py`, `AcademicMap/src/main.py` | Environment variables are the only credential source; committed files contain no secret | V2 secret scanner passes |
| Single extraction prompt | `extraction.runner` imports `_load_extraction_prompt()` from `extraction.resources`; `resource_path()` resolves `methods_relationship_code_2/resources/` | `test_object_ontology_v2.py`, `test_ablation_alignment.py` | `shared/resource_loader.py`, `extraction/resources.py`, prompt manifest and tests | One official prompt under `resources/`; remove the obsolete duplicate | One prompt, one loader, manifest SHA-256 matches |
| Candidate discovery | `kg_constraints.pipeline.run_constraint_pipeline()` calls `discover_topk_candidates()` or incremental community discovery | entity resolution and incremental tests | `kg_constraints/candidates.py`, precision-first config | Mutual Top-K for expensive review; preserve one-way pairs as audit-only metrics | Mutual metrics and asymmetric-negative tests pass |
| Entity SAME decision | `kg_constraints.canonicalization` delegates to `entity_resolution.canonicalization.canonicalize_profiles()` | `test_deepseek10_entity_resolution.py`, `test_constraints_pipeline.py` | `entity_resolution/canonicalization.py`, `entity_resolution/entity_rules.py`, new V2 decision service | Deterministic/registry/human SAME may apply; LLM-only SAME is review-only; head-term and contradiction gates | Gold SAME precision >= 0.98 and zero false merges |
| Registry safety | `kg_constraints.pipeline` registers canonicalization through `CanonicalRegistry.register*()` | entity resolution and incremental tests | canonicalization, registry validation, semantic gates | Direct evidence only, non-transitive merge, max component 5, multiple-ID conflict blocks release | Component and canonical-ID conflict tests pass |
| Community routing | Incremental routing uses `build_community_routes()` then global fallback; final audit uses `detect_final_communities()` | `test_deepseek11_incremental_resolution.py`, `test_constraints_pipeline.py` | `kg_constraints/community.py`, pipeline and config | Full profile fails fast without Leiden; global fallback requires explicit opt-in | No silent fallback; routed count is positive in fixture test |
| Evidence spans | Extraction normalization stores relationship evidence; `kg_constraints.validation` locates text; bundle validation currently accepts legacy location records | DeepSeek 9 post-extraction tests | `kg_constraints/evidence_spans.py`, validation, bundle | Exact Python character spans, legacy migration, quarantine, focal-method coreference | Zero invalid accepted spans |
| Entity visibility state | `build_constraint_bundle()` emits entities and relationships; web graph currently derives connected and full graphs | constraint and web tests | bundle/entity status helper, web bundle service and UI | `connected`, `mentioned_only`, `unresolved`, `quarantined`; default graph is connected-only | State counts and default graph tests pass |
| Web application | `python -m src.web_app`; `create_app()` contains routes plus embedded HTML/CSS/JS; writes use `ReleaseManager` | `test_web_jobs.py` | `src/web_app.py`, `src/routes/`, `src/services/`, `templates/`, `static/` | App factory plus public/admin blueprints, local assets, Bearer admin token, quality UI | `/` and `/api/results` return 200 offline; browser console has no blocking error |
| Packaging and versions | Split requirements files, configuration manifests, and runtime paths are scattered | compile/tests | `pyproject.toml`, requirements, release manifest helper, docs | Dependency groups, relative runtime paths, explicit V2 component versions | Clean compile/install metadata checks pass |
| Start/stop operations | `src.web_app.parse_args()` starts Flask directly | web smoke tests | four V2 start/stop scripts | PID-scoped startup, health wait, localhost default, no broad Python termination | Windows and Linux script contract tests pass |

## Verified discrepancies before implementation

- The copied baseline test run produced `99 passed, 2 failed, 3 skipped`.
- One failure is the known drift between the resource prompt and the obsolete
  duplicate prompt.
- The second failure is the corresponding ontology/prompt manifest lock.
- `web_app.py` contains the page, CSS, JavaScript, public routes, and admin
  routes in one 1,800+ line module.
- The active Candidate path is `kg_constraints`; the older `synonyms` package
  remains part of the Baseline path and is not the V2 decision authority.
- Existing Candidate canonicalization can apply an LLM-returned `SAME`;
  V2 must change this to review-only.
- Existing Top-K discovery unions directed neighbors; it does not require
  mutual membership.
- The project already has a non-transitive direct-edge check, but lacks the V2
  size limit and complete release-blocking semantic report.
- Existing evidence validation records locations, but the V2 contract requires
  explicit source/trigger/target character spans and deterministic quarantine.

## Final modular Web map

- `AcademicMap/src/web_app.py`: app factory and CLI only.
- `AcademicMap/src/routes/public.py`: viewer, results and quality status.
- `AcademicMap/src/routes/admin.py`: Bearer-authenticated jobs and publication gate.
- `AcademicMap/src/services/*.py`: bundle, release and job services.
- `AcademicMap/templates/index.html` and `AcademicMap/static/`: offline modular UI.
- `academicmap_pipeline/versioning.py`: release manifest.
- `tools/offline_validation_v2.py`: zero-network deterministic replay.
