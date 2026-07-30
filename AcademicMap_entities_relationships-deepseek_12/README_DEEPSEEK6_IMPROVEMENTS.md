# DeepSeek 10 Compared with DeepSeek 6

DeepSeek 10 leaves the AcademicMap classification and per-paper extraction logic unchanged, then adds an auditable correction layer before final publication.

The main improvements are relationship evidence/type validation, controlled relationship-name normalization, one global name-plus-context entity-resolution pass, rules-first decisions, cached EDC review for unresolved pairs, stable IDs, non-transitive merging, post-merge quality checks, and Baseline/Candidate review.

The purpose is to measure each improvement independently and then combine the useful parts without hiding model cost or introducing repeated entity-pair decisions. `baseline` remains the DeepSeek 6 reference; `synonym_only`, `relation_only`, `rules`, and `full` provide the corresponding ablations.
