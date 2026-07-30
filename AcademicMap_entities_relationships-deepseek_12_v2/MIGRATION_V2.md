# Migration to AcademicMap V2

## Registry

Back up the V1 Registry and decision database, then run V2 in shadow mode. V2 reuses existing canonical IDs when identity is unambiguous, refuses components containing multiple existing IDs, and records decision sources. Do not invent IDs for absent entities; use the supported normalized-name decision key.

## Evidence

Old locations or prose evidence without exact source/trigger/target spans are labelled `legacy_unverified`. They remain quarantined with relationship ID, original evidence, rejection reason and validation stage. Re-extract or migrate from title/abstract text before Candidate publication.

## LLM-only SAME

Cached or new LLM-only SAME is not replayed automatically. It enters review unless deterministic, Registry or human-approved evidence independently authorizes it. Existing decision caches are evidence, not approval.

## Known wrong merges

Four historical pairs are stored as DIFFERENT in `approved_entity_decisions.yaml` using observed V1 ontology types and normalized names. To undo an already published merge, rebuild Candidate from unmerged raw progress and a Registry backup; do not edit only the rendered Bundle.

## Bundle preview

A V1 Bundle can be supplied to `src.web_app` for Baseline viewing. V1 Candidate outputs, old evidence, old LLM caches, old community membership and previous PASS labels cannot be treated as V2 results without V2 replay and gates.

## Safe sequence

1. Preserve and hash V1.
2. Install V2 dependencies.
3. Import the Registry backup in shadow mode.
4. Run deterministic tests and offline replay.
5. Run a live update only when environment credentials exist.
6. Review quarantine and SAME queue.
7. Publish constrained Candidate only after all semantic gates pass.
