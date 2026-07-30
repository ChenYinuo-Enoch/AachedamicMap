# AcademicMap V2

AcademicMap V2 is a precision-first, auditable evolution of `AcademicMap_entities_relationships-deepseek_12`. The V1 directory is a read-only baseline; all implementation changes live in this V2 directory. Component versions are `0.12.0-v2`, `precision-first-v2`, `evidence-span-v1`, and `modular-web-v2`.

## Structure

- `academicmap_pipeline/`: orchestration and reproducible release manifests.
- `methods_relationship_code_2/entity_resolution/`: mutual top-k, precision gates and gold evaluation.
- `methods_relationship_code_2/kg_constraints/`: validation, Registry, community routing and quality gates.
- `AcademicMap/src/routes/` and `services/`: modular public/admin API.
- `AcademicMap/templates/` and `static/`: offline viewer and pinned vendor assets.
- `benchmarks/entity_resolution_gold_v2.json`: 64 labelled pairs.

## Install

~~~powershell
py -m venv .venv-v2
.venv-v2\Scripts\python -m pip install -r AcademicMap\requirements.txt
~~~

~~~bash
python3 -m venv .venv-v2
.venv-v2/bin/python -m pip install -r AcademicMap/requirements.txt
~~~

`pyproject.toml` defines bounded core, web, community, neo4j and dev groups. `AcademicMap/requirements.txt` mirrors runtime groups.

## Environment variables

Use `AcademicMap/.env.example` as documentation only. Set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL` and optionally `ACADEMICMAP_ADMIN_TOKEN` in the process environment. Never commit values. Admin requests use `Authorization: Bearer <token>`; the legacy header remains temporarily accepted for migration.

## Viewer

Use `./start_academic_map_v2.ps1` or `./start_academic_map_v2.sh`. The default URL is `http://127.0.0.1:7860`. The scripts check venv, imports, port, PID ownership and `/api/results`; they never call an LLM. Matching stop scripts validate the command line and never terminate unrelated Python processes.

Manual command:

~~~powershell
cd AcademicMap
..\.venv-v2\Scripts\python -m src.web_app --host 127.0.0.1 --bundle-path outputs/academic_map_bundle.json --port 7860
~~~

## Baseline and Candidate

Baseline is the previously published graph. Candidate is the V2 constrained graph. Candidate publication is blocked unless `constraint_report.json:quality_gates.passed` is true. The viewer shows active view, Candidate gate, review queue, quarantine count, entity state, decision source and exact evidence. Old bundles are previews, not proof of V2 correctness.

## Precision-first entity resolution

Retrieval requires mutual top-k in name/profile channels. Automatic SAME is limited to deterministic equivalence, trusted Registry identity and human approval. Profile-only and LLM/cache-only SAME are review-only. Name/profile thresholds, head-term compatibility, a second contradiction check, maximum component size five, existing canonical-ID conflict checks and direct-to-canonical edges prevent unsafe closure. Four historical bad merges are persistent DIFFERENT name-key decisions.

## Evidence and entity states

Accepted relationships require source, trigger and target character spans in one document field and sentence, with start-inclusive/end-exclusive indexes and exact slice verification. Legacy evidence becomes `legacy_unverified` and is quarantined. Entities are `connected`, `mentioned_only`, `unresolved` or `quarantined`; the default graph contains connected nodes only.

## Quality gates and community routing

Blocking gates include structural references, LLM-only applied SAME, oversized components, canonical conflicts, gold precision below 0.98, any false merge, invalid accepted evidence, prompt/manifest mismatch, secret findings, missing required Leiden dependencies and silent global fallback. Recall is a warning metric. Full profile preflights `python-igraph` and `leidenalg`; global fallback is disabled unless explicitly configured.

## Incremental updates

Incremental resolution routes new entities through top communities, deduplicates candidate pairs, preserves Registry IDs and performs no old-old pair request. Without environment credentials, only deterministic offline validation is claimed:

~~~text
OFFLINE_VALIDATION=PASS
LIVE_LLM_VALIDATION=NOT_RUN_NO_ENV_CREDENTIALS
~~~

## Test

~~~powershell
python -m compileall AcademicMap methods_relationship_code_2 academicmap_pipeline
python tools/secret_scan.py
python tools/offline_validation_v2.py
python -m pytest -q -p no:cacheprovider
~~~
