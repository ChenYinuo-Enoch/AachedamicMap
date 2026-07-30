# DeepSeek 9: Post-extraction correction

DeepSeek 9 keeps the DeepSeek 6 extraction pipeline and adds a conservative
correction layer after raw entities and relationships have been produced.

## What changed

1. Relationship evidence is located back in the title or abstract with field,
   sentence index and character offsets. Missing evidence is quarantined locally;
   no LLM is called to rescue it.
2. Relationship names use a fixed alias table first, then Domain/Range-filtered
   schema embeddings, and only unresolved cases are sent to a restricted LLM
   choice among at most five legal relations.
3. Entity candidates use exact top-k cosine search in two same-type channels:
   name vectors and context-profile vectors. Embeddings only retrieve candidates.
4. Deterministic rules resolve approved aliases, surface variants, explicit
   in-paper abbreviations and conservative plurals. Version, dimension and type
   conflicts are blocked locally. Only unresolved pairs call EDC.
5. Every member must have a direct `SAME` decision with the final canonical
   entity. Transitive `A=B, B=C, therefore A=C` merging is forbidden.
6. DeepSeek 6 synonym pairs and untrusted old Registry aliases are reviewed again;
   they are not accepted merely because an earlier version merged them.
7. Stable Registry IDs are retained where safe. Relationships are deduplicated
   after canonicalization and rechecked for schema, endpoint, paper and evidence
   validity.
8. Leiden runs only after the candidate graph is built and produces soft audit
   warnings. It cannot approve, reject or change a merge and cannot block release.
9. AutoSchema is an offline sidecar. The online pipeline only writes observations
   and a request file, so schema discovery cannot delay or fail graph publication.

## Important outputs

```text
AcademicMap/outputs/constraints/
  candidate_unified_bundle.json
  constraint_report.json
  review_queue.json
  structure_audit.json
  schema_observations.json
  schema_sidecar_request.json
  canonical_registry.sqlite3
```

The default `shadow` mode keeps the DeepSeek 6 graph official while exposing the
DeepSeek 9 candidate graph for review. Use `enforce` only after the audit set meets
the required precision and hard-constraint thresholds.
