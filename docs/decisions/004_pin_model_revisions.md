# 004 — Pin model checkpoint revisions

**Date:** 2026-08-23   **Status:** accepted, **not yet implemented**

## Decision
Every model entry in `configs/model_registry.yaml` carries a `revision` field. It is currently
`null` for all entries; `src/hf_adapter.load_model` logs a warning on every load of an unpinned
model. Before the first Phase 2 result is recorded, all Phase 2 entries must be pinned to a commit
SHA.

## Context
The precursor did not record model revisions. Its results say "Qwen2.5-0.5B-Instruct" without saying
*which* Qwen2.5-0.5B-Instruct, so they cannot be exactly reproduced if the repo is updated.

This project's central Phase 2 measurement is a **difference between checkpoints**. If one stage's
weights are silently updated between the run that measured base and the run that measured DPO, the
measured "training-stage effect" partly reflects an upload. That failure would be invisible in the
results and nearly impossible to diagnose later.

## Alternatives considered
- **Leave revisions unpinned** (precursor behaviour). Rejected: a stage-difference project cannot
  tolerate a moving definition of a stage.
- **Vendor the weights locally.** Maximally reproducible; rejected as ~8 GB of untracked binaries
  with no provenance advantage over a SHA, given HF serves by revision.
- **Pin now, before any run.** Considered and *not* chosen only because the SHAs should be resolved
  and recorded in the same act as the first real load, so the recorded SHA is demonstrably the one
  used. Hence "accepted, not yet implemented" with an enforcement point below.

## Why chosen
A SHA is free, is checked by the HF client, and turns "the model" into a fact rather than a name.
The warning makes the gap loud rather than silent in the interim.

## Enforcement
- `load_model` warns whenever `revision is null`.
- Every experiment record must state repo id **and** revision; "unpinned" is an acceptable value
  only for exploratory runs, which must be labelled exploratory.
- No Phase 2 result enters `results/tables/` from an unpinned checkpoint.

## Risks
- Pinning to a SHA that is later deleted or made private. Low, and detectable at load time.
- Friction: contributors must update the SHA to upgrade a model. That friction is the point.

## What would make us revisit
Nothing foreseeable. If anything, this should be extended to pin dataset revisions too, once Phase 3
starts consuming the SFT/DPO mixtures — those are equally mutable and equally load-bearing.
