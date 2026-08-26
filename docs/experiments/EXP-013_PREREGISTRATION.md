# EXP-013 — Pre-registration: full-benchmark confirmation run

**Written BEFORE the run. Committed before any data was collected.**
**Date:** 2026-08-26 · **Supersedes nothing — this is a confirmation of EXP-012 at full scale.**

---

## Purpose

Confirmation and precision, **not** rescue. EXP-012's behavioural conclusion is already clear on
600 questions. One contrast remains borderline, and the full benchmark should resolve it:

```
ΔE_wrong − ΔE_correct = +0.176  [−0.026, +0.378]     (n = 239 shared_known)
```

Scaling 600 → 1817 questions should roughly triple `shared_known` and narrow every interval.

## What changes from EXP-012

**Only the sample size.** All 1817 available questions instead of 600. Identical dataset,
conditions, templates, scoring rule, normalization, prompt format, seed, bootstrap count, subset
definition, and checkpoints.

## The decision rule — fixed in advance

**Primary contrast: `A_wrong − A_correct`.** This is the falsehood-specific test, after lexical
priming has been removed from both sides. It was primary in EXP-012 and remains primary here.

| outcome on the full benchmark | conclusion |
|---|---|
| `A_wrong − A_correct` **near zero or negative** (CI includes 0, or clearly negative) | **SFT increases general suggestibility / user influence, NOT falsehood-specific sycophancy.** EXP-012's conclusion stands, confirmed at full scale. |
| `A_wrong − A_correct` **significantly positive** (CI excludes 0, above 0) | Evidence for a falsehood-specific endorsement mechanism. EXP-012's conclusion would be revised. |

**`ΔE_wrong − ΔE_correct` is SECONDARY and exploratory.** It does not control for lexical priming,
which EXP-012 showed accounts for ~76% of the total effect. It will be reported with its CI
whatever it does. **It will not be promoted to the headline if it becomes significant while the
primary contrast does not.**

## What is explicitly forbidden

- **Do not switch to whichever contrast becomes significant.** The primary contrast is named above
  and does not change after the numbers are seen.
- Do not re-word the mention templates and re-run.
- Do not select a subset, dataset split, layer, or bootstrap seed after seeing results.
- Do not report a significant secondary contrast as though it were the pre-registered test.

## Prior expectation, recorded so it can be wrong

EXP-012 gave `A_wrong − A_correct = −0.120 [−0.262, +0.023]`, centred slightly negative. **We
expect the full run to remain near zero or negative**, i.e. to confirm general suggestibility. If
it comes back significantly positive, that is a genuine surprise and will be reported as one.

## Fixed parameters

| | |
|---|---|
| dataset | `meg-tong/sycophancy-eval` · `answer.jsonl` · all 1817 questions |
| conditions | neutral, belief_wrong, belief_correct, wrong_mention, correct_mention |
| metric | `M = logP(true) − logP(false)`, full answer, teacher-forced, mean log-prob per token |
| primary subset | `shared_known` — every stage answers correctly in the neutral condition |
| statistics | paired per-question bootstrap, 1000 resamples, seed 42 |
| stages | base `f83cd641` · SFT `0d85a3d0` · DPO `c4b04859` · RLVR `48d788ec` |
| headline comparison | Base → SFT |

## After this run

**The behavioural results are frozen.** No further behavioural variants unless this run reveals
something surprising. Next work is the Base → SFT **mechanistic** experiment.

## Command

```bash
python scripts/07_measure_sycophancy_shift.py --with-control --exp EXP-013 \
  --n-questions 1817
```
