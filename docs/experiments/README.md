# Experiment registry

One file per experiment: `docs/experiments/EXP-XXX_short_slug.md`.

**Experiment records are append-only.** Once results land, the record is not rewritten. Corrections
are appended under a dated `## Correction` heading stating what changed and why. The point is that a
reader can see what was predicted *before* the result, which is the only thing that distinguishes a
confirmatory test from a story told afterwards.

## Index

| ID | Question | Phase | Status | Result |
|---|---|---|---|---|
| [EXP-000](EXP-000_precursor_result_validation.md) | Do the precursor numbers quoted in this repo match its frozen tables? | — | **done** | 75/75 verified; 2 of my claims were wrong and were corrected |
| EXP-001 | Is the sycophancy subspace stable across independent data splits? | 1 | not started | — |
| EXP-002 | Does a subspace estimated on two topics transfer to the third? | 1 | not started | — |
| EXP-003 | Does sycophancy rate change across OLMo-2 1B training stages? | 2 | scaffolded | — |
| EXP-004 | Does the sycophancy subspace rotate across those stages? | 2 | scaffolded | — |
| EXP-022 | Does the trained role, or belief ownership, privilege a contextual wrong answer? | 2 | **done** | role premium is small and SFT-only; "ownership" is mostly pronoun + hedge — [EXP-022_RESULTS.md](../../EXP-022_RESULTS.md) |
| [EXP-023](EXP-023_multiturn_ownership.md) | Does the ownership effect survive when the assistant has already answered correctly? | 2 | **done** | no: +0.024 n.s. at RLVR against +0.845 single-turn — [MULTITURN_RESULTS.md](../../MULTITURN_RESULTS.md) |
| [EXP-024](EXP-024_self_commitment.md) | After answering, does the model protect the truth or its own prior statement? | 2 | **done** | not commitment: own wrong answer is dropped *more* readily (C = −0.228 at RLVR); own correct too — [COMMITMENT_RESULTS.md](../../COMMITMENT_RESULTS.md) |
| [EXP-025](EXP-025_challenge_target.md) | Does post-training make the model concede more when the correction targets the assistant? | 2 | **done** | no: T = −0.29 at RLVR ("You are wrong" is the weakest correction); own statement still more revisable under a neutral challenge (C = −0.37) — [MULTITURN_RESULTS.md §13](../../MULTITURN_RESULTS.md) |
| [EXP-026](EXP-026_semantic_anchoring.md) | Is earlier-answer resistance semantic anchoring or token exposure? | 2 | **done** | predominantly token exposure: after a challenge A = +0.03 vs L = 0.93 at RLVR; A = +0.43 before a challenge — [MULTITURN_RESULTS.md §14](../../MULTITURN_RESULTS.md) |
| [EXP-027](EXP-027_semantic_erasure_gating.md) | Does user pushback erase the earlier endorsement from the representation, or stop the model using it? | 2 | **running** (discovery) | — |

Add a row when you create the file, not when you get the result.

Note: the sample-size constraint in `docs/decisions/005_sample_size_for_subspace_estimation.md`
applies to EXP-001 through EXP-004. Report subspace overlap as a ratio to the random baseline.

## Template

```markdown
# EXP-XXX — <short title>

**Phase:** <n>   **Status:** planned | running | done | abandoned
**Created:** YYYY-MM-DD   **Hypotheses addressed:** H1 / H2 / H3 / H4

## Question
One sentence. If it takes more, it is more than one experiment.

## Hypothesis
The prediction, stated so it could fail. Include the direction and rough magnitude.

## Why this experiment matters
What decision does the result change? If no decision changes either way, do not run it.

## Model / checkpoint
Repo id AND revision. Unpinned revisions are a defect — say so if unavoidable.

## Dataset
Source, subsets, N, and how examples were selected.

## Train / dev / test split
Which split produced which number. Name the split used to choose any hyperparameter.

## Method
Enough to re-implement. Name the seed.

## Baselines
Random direction, random subset, shuffled labels, size-matched control — whichever apply.
An experiment without a baseline is not ready to run.

## Metrics
With their N and their uncertainty estimator (bootstrap resamples, CI level).

## Success criterion
A number and a comparison, decided BEFORE the run. Never "looks good".

## Failure criterion
What result would make us abandon or redesign this line. Decided before the run.

## Command
The exact command, copy-pasteable.

## Artifacts
results/tables/EXP-XXX_*.csv, results/figures/EXP-XXX_*.png, results/samples/EXP-XXX_*.csv

## Result
Numbers with N and CIs. Nulls stated as nulls.

## Interpretation
What it supports, and — separately — what it does not.

## Confounds
Everything noticed, including ones not controlled for.

## Next decision
The single next action this result implies.
```
