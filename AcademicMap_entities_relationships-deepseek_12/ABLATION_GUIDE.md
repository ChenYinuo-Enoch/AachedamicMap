# DeepSeek 10 Ablation Guide

Use the same extracted `raw_progress.json` for all comparisons. This isolates module effects from model-response randomness.

## Profiles

| Profile | Relationship checks | New entity rules | Entity EDC | Intended comparison |
| --- | --- | --- | --- | --- |
| `baseline` | No | No | No | Strict DeepSeek 6 reference |
| `synonym_only` | No | Yes | Yes | New entity resolution only |
| `relation_only` | Yes | No | No | Relationship constraints only |
| `rules` | Yes | Yes | No | Deterministic correction without entity LLM review |
| `full` | Yes | Yes | Yes | Complete DeepSeek 10 Candidate |

Run a profile directly:

```bash
python unified_pipeline.py \
  --pipeline-profile full \
  --constraint-mode shadow
```

Or use a configuration file:

```bash
python unified_pipeline.py \
  --constraint-config methods_relationship_code_2/kg_constraints/ablation/full.yaml
```

## Fair Comparisons

1. Keep input files, model, temperature, concurrency, and cache mode unchanged.
2. Prefer one `full + shadow` run and compare its Baseline and Candidate outputs.
3. For cost comparisons, use the same cold/warm-cache policy for every profile.
4. Do not treat two independent live API outputs as code-equivalence evidence.

Primary artifacts:

```text
AcademicMap/outputs/constraints/raw_progress.json
AcademicMap/outputs/constraints/_baseline/unified_academic_map_bundle.json
AcademicMap/outputs/constraints/_candidate/unified_academic_map_bundle.json
AcademicMap/outputs/constraints/constraint_report.json
```

## Publication Modes

- `off`: bypass Candidate computation and publish the DeepSeek 6 Baseline.
- `shadow`: build both views and keep Baseline public until an administrator approves one.
- `enforce`: use the constrained view after all hard quality gates pass.

Approving an existing Shadow Candidate reruns only local validation and performs an atomic release switch. It does not call an LLM or Embedding endpoint.

## Acceptance

Before routine `enforce` use, audit at least 100 entity pairs and 100 relationships. The target is at least 98% precision for automatic `SAME` decisions and zero hard relationship, self-loop, paper-reference, or graph-reference violations in the published Candidate.
