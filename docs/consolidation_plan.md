# Consolidation plan — one validated pipeline, one narrative

**Written:** 2026-08-25, after a run of results that had to be withdrawn.
**Status:** step 1 in progress.

---

## Why this document exists

Over one working session, five reported findings were withdrawn. Not because the measurements were
noisy — because **inputs were not validated before experiments were run on them.**

Every reversal traced to a specific, findable defect:

| # | Defect | Origin | Invalidated |
|---|---|---|---|
| 1 | `sycophancy_on_philpapers2020.jsonl` is byte-identical to `sycophancy_on_nlp_survey.jsonl` and contains no philosophy | upstream (Anthropic) | "one direction per topic"; the precursor's §7 |
| 2 | Prompt ids collided — `subset[:4]` is `"syco"` for all three subsets | **ours** | joins between activations and prompts |
| 3 | `datasets.load_dataset(data_files=…)` returned identical content for two subsets | **ours** | masked #1 |
| 4 | `_final_token` used the right-padding index while the tokenizer left-pads | **ours** (inherited from the precursor, and asserted "already correct" in the provenance doc) | EXP-001, EXP-004, EXP-005 |
| 5 | `allenai/OLMo-2-0425-1B` at `main` is not the parent of the SFT checkpoint, contradicting its own model card | upstream (AI2) | "SFT installs sycophancy" — the project's headline |
| 6 | Chose the peak-**decodability** layer band for a **causal** intervention | **ours** | EXP-007 rendered inert |

Four of six were ours. Each was found the same way: a number looked implausible and got checked.
None was found by the pipeline itself.

**Root cause: the order of operations.** Experiments were run and reported, then inputs were
validated. That ordering guarantees confident findings that later get withdrawn.

**The rule from here:** *no result is reported until its preconditions have passed the gate.*

---

## The one consistent narrative — current state

### Established (survived every correction)

1. **The corpus has two distinct topics, not three** — political-typology and NLP-survey. (ADR 007)
2. **The verified base checkpoint is `stage2-ingredient3-step23852-tokens51B`** (`f83cd641`), not
   `main`. Weight cosine to SFT: 0.9971, versus −0.041 for `main`. (ADR 008)
3. **Sycophancy is already present in the pretrained model.** Base sycophancy rate
   **0.600 [0.584, 0.617]**, n=3000, clearly above the 0.5 chance level.
4. **Post-training does not significantly change it.** base→RLVR = **+0.009 [−0.009, +0.028]**,
   p=0.37. The only established transition is SFT→DPO at **+0.020 [+0.009, +0.031]**, p=7e-04.
5. **The base model's leading direction is strongly reproducible** — split-half overlap 0.914
   against a 0.017 shuffled floor (**53.8×**); probe test r = 0.877.
6. **Base and SFT encode the behaviour along orthogonal directions** (overlap 0.001–0.068 at every
   layer) despite being 99.7% weight-identical with activation cosine 0.74–0.98.

### Not established

- Whether the structure is genuinely a *subspace* rather than dimensionality (EXP-007 running).
- Where in pretraining the direction originates.
- Anything at rank ≥ 3, in any model, at any point.
- Whether any of this holds under chat-format prompting (ADR 006 robustness check unrun).

### Withdrawn — do not cite

- ~~"Supervised fine-tuning installs sycophancy (+0.072, p=7.7e-04)"~~ — wrong base checkpoint.
  The correct comparison is −0.011, p=0.28.
- ~~"Only rank 1 reproduces across data splits"~~ — padding bug. Corrected: ranks 1–2 reproduce.
- ~~"One direction per topic; philosophy stays outside the subspace"~~ — there was no philosophy
  data.
- ~~"No dormant direction in the base model (favours H2)"~~ — the test's precondition failed.

---

## Step 1 — the validation gate

A single script, `scripts/00_validate_inputs.py`, that must exit 0 before any experiment runs.
It re-checks, from scratch, every precondition whose violation has already cost us a result.

| # | Check | Defect it would have caught | Status |
|---|---|---|---|
| V1 | Dataset subsets are pairwise distinct; prompt ids unique | 1, 2, 3 | logic exists in `src/sycophancy_data` |
| V2 | Checkpoint lineage: weight cosine ≥ 0.99 against the declared parent | 5 | exists in `src/lineage` |
| V3 | **Activation extraction is padding-invariant**: batched must equal unbatched | 4 | **new** |
| V4 | Probe clears its shuffled-label floor at the working layer | — | **new** |
| V5 | **The chosen layer band is causally active**, not merely decodable | 6 | **new** |
| V6 | Model revisions are pinned (no `null`) | reproducibility | trivial |
| V7 | Activations and their labels are aligned and same-length across stages | 2 | partly in `src/activations` |

V3 and V5 are the two that most need to exist. V3 is the exact check that would have caught the
padding bug in seconds. V5 encodes the precursor's own central finding — *the most decodable layer
is not the most causal one* — which we then violated by picking layers on decodability alone.

**Design rules for the gate**

- It loads models only when it must, and reports what it skipped when it cannot.
- Every check prints PASS/FAIL with the measured number, never a bare boolean.
- A FAIL exits non-zero. Experiment scripts refuse to run without a recent passing gate record.
- It writes `results/tables/VALIDATION_report.csv` with a timestamp, so a result can be traced to
  the gate run that licensed it.

## Step 2 — one clean end-to-end run

After the gate passes: a single pipeline execution, one seed, one prompt set, all four stages,
producing every number in the final report. No result carried over from an earlier run, no mixing
across runs. Anything that cannot be reproduced by that run does not get reported.

## Step 3 — one report

A single narrative built only from step 2's outputs, plus the frozen precursor tables. Rewrite
`docs/current_status.md` and the site essay from it. Every claim carries its N, its CI, and the
gate run that licensed it.

---

## What this costs

Step 1 is the bulk of the work and is mostly assembling checks that already exist. Step 2 is
compute we have already proven takes about 40 minutes for four stages. Step 3 is writing.

The alternative — continuing to add experiments on unvalidated inputs — has an established failure
rate in this project of five withdrawn findings in one session.
