# Object Ontology Evaluation

This directory contains an extraction-only runner for comparing entity typing and Object-related relations without running synonym resolution, constraints, or final bundle assembly.

```bash
python ontology_evaluation/run_extraction_only.py \
  --structured ../AcademicMap_entities_relationships-deepseek_6/AcademicMap/outputs/academic_map_bundle.json \
  --llm-config AcademicMap/llm_config.json \
  --run-root ontology_evaluation/results/object_v2 \
  --paper-workers 4 \
  --request-timeout 900
```

`--structured` accepts either the original structured-output record list or an
AcademicMap bundle containing that list under `records`. The latter reuses an
already classified corpus without rerunning the AcademicMap stage.

`--request-timeout` changes only how long this evaluation command waits for the
same API response. It does not alter prompts, sampling settings, token limits,
or any extraction rule.

The runner uses the production per-paper extraction worker unchanged. It writes each paper to its own run directory and records only non-secret model settings in `extraction_summary.json`.
