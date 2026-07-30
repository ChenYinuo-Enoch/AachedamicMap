

# DeepSeek 11 Object Ontology Experiment

DeepSeek 11 is copied from DeepSeek 10 and changes only the entity/relation ontology needed to represent research objects more accurately. DeepSeek 10 remains the unchanged comparison baseline.

`Object` now explicitly means the thing being studied or acted on. It includes physical and biological targets such as UAVs, vehicles, tumors, and proteins, as well as informational or sensory targets such as images, videos, point clouds, trajectories, LiDAR, fMRI, masks, embeddings, and matrices when the paper directly studies or processes them.

The relation ontology now supports evidence-backed `Model/Method -> Object` links for using, acting on, training/evaluation data, generation, application, processing, detection, segmentation, classification, reconstruction, estimation, retrieval, tracking, prediction, manipulation, and control. It also supports `Object -> Performance_Qualitative` through `suffers_from`. No entity subtype, fixed Object-last rule, or new orphan DROP behavior is added.

## DeepSeek 10 Foundation

DeepSeek 10 keeps the DeepSeek 6 classification and per-paper extraction behavior, then combines the most useful later improvements in one auditable pipeline:

- DeepSeek 7: clearer module boundaries and detailed timing.
- DeepSeek 9: relationship evidence checks, relationship-name normalization, post-merge validation, and Baseline/Candidate review.
- DeepSeek 6-synonym: global name/profile dual-channel retrieval, rules-first decisions, cached EDC review, non-transitive merging, and stable entity IDs.

The new entity engine runs globally once. It no longer repeats the same entity-pair decision inside each theme and again across themes.

## Incremental Update

After the first complete build, a newly uploaded paper now follows this path:

```text
AcademicMap incremental classification (paper_id + top_theme)
-> extract relationships only for the new paper
-> Baseline checks only synonym pairs touching a new entity
-> Candidate validates only new relationships
-> route unresolved new entities to up to two prior Leiden communities
-> run the original dual-channel Top-8 + rules + cache + EDC inside those communities
-> use global symmetric Top-8 only when no unique existing SAME is found
-> update stable IDs, rebuild local bundles, and run one local Leiden audit
```

The community is only a search shortcut. It cannot merge or reject an entity. A merge still requires an approved rule, Registry identity, human decision, or EDC `SAME`, and every accepted member must be directly `SAME` with the final canonical entity.

Old per-paper extraction is located by stable `paper_id`, not by a paper's current sequence number. Released synonym mappings and entity types are frozen; an incremental run only appends decisions involving new entities. The detailed audit is stored in:

```text
AcademicMap/outputs/constraints/incremental_delta_progress.json
AcademicMap/outputs/constraints/entity_retrieval_index.json
AcademicMap/outputs/constraints/constraint_report.json
```

If the prior Registry, Candidate bundle, constrained progress, or algorithm/Schema fingerprint is incompatible, Candidate records the reason and safely falls back to its existing complete rebuild. Missing Leiden membership only disables community routing and uses global Top-8; it does not force a model-heavy rebuild.

## Default Run

```bash
python unified_pipeline.py --pipeline-profile full --constraint-mode shadow
```

The default `full + shadow` run produces two views from the same immutable `raw_progress.json`:

- **Baseline**: reproduces the original DeepSeek 6 synonym workflow.
- **Candidate**: applies relationship checks and the new global entity-resolution workflow.

Shadow mode keeps the Baseline as the public graph. An administrator can preview both views and publish the already-built Candidate after local quality validation; publishing does not rerun the model or Embedding service.

## Main Flow

```text
AcademicMap classification
-> four-process per-paper extraction
-> immutable global raw_progress.json
-> Baseline and Candidate branches
```

The Candidate branch performs:

```text
evidence and type checks
-> relationship-name normalization
-> global entity profiles
-> name/profile dual-channel top-8 retrieval
-> hard rules and approved human decisions
-> cached EDC for unresolved pairs
-> stable IDs and non-transitive merging
-> relationship rewrite and deduplication
-> post-merge quality validation
-> Leiden structure audit
-> Candidate graph
```

Embedding only finds pairs worth checking. It never decides `SAME`; only deterministic rules, approved decisions, or EDC can do that. Every member must have a direct `SAME` decision with its canonical entity, so `A=B` and `B=C` cannot silently imply `A=C`.

## Ablation Profiles

```text
baseline       DeepSeek 6 behavior only
synonym_only   replace only entity synonym resolution
relation_only  add only relationship constraints
rules          relationship constraints plus local entity rules, without entity EDC
full           relationship constraints, rules, EDC, Registry, and post-checks
```

Example:

```bash
python unified_pipeline.py \
  --pipeline-profile synonym_only \
  --constraint-mode shadow
```

Recommended comparisons:

- `baseline` vs `synonym_only`: value of the new entity-merging method.
- `baseline` vs `relation_only`: value of relationship constraints.
- `rules` vs `full`: EDC quality gain and cost.
- `baseline` vs `full`: total system improvement.

Ready-made YAML files are under `methods_relationship_code_2/kg_constraints/ablation/`.

## Outputs

```text
AcademicMap/outputs/constraints/raw_progress.json
AcademicMap/outputs/constraints/_baseline/unified_academic_map_bundle.json
AcademicMap/outputs/constraints/_candidate/unified_academic_map_bundle.json
AcademicMap/outputs/constraints/constraint_report.json
AcademicMap/outputs/constraints/review_queue.json
AcademicMap/outputs/constraints/structure_audit.json
```

Legacy preview filenames remain available for API compatibility. AutoSchema stays offline and only approved extensions affect a later run.

## Compatibility

Existing commands remain valid:

```bash
python unified_pipeline.py ...
python -m src.main ...
python -m src.web_app ...
python -m src.incremental_worker ...
```

DeepSeek 6, 7, 8, 9, 10, and 6-synonym remain independent comparison versions and are not modified by DeepSeek 11.
