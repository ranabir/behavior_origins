# EXP-000 — Precursor result validation

**Phase:** — (migration)   **Status:** done
**Created:** 2026-08-23   **Hypotheses addressed:** none (a provenance check, not a scientific test)

## Question
Do the precursor numbers quoted in this repository's essay and summary match the precursor's own
frozen result tables?

## Hypothesis
They should. Any mismatch is a transcription error introduced during migration, or a claim that was
taken from README prose rather than from a table.

## Why this experiment matters
Part A of this repo restates another project's findings. If a restated number drifts from its
source, the restatement is indistinguishable from a fabrication, and every downstream phase inherits
the error. This check is the reason the essay's numbers can be trusted.

## Model / checkpoint
None loaded. Pure table arithmetic.

## Dataset
`results/precursor/tables/*.csv` (16 frozen tables) and
`data/sycophancy/qwen_prompt_preferences.csv` (n=499).

## Method
75 assertions covering dataset composition, sycophancy rates, per-layer probe metrics, control
probes, the layerwise causal sweep, the four single-direction intervention families, the subspace
ablation sweep, the topic-capture table, the singular spectrum, and the sub-type cosine matrix.
Tolerance 5e-3 for floats (claims are quoted to at most 3 significant figures); exact match for
counts and labels.

## Baselines
Not applicable.

## Metrics
Count of passing assertions.

## Success criterion
75/75 pass, exit code 0.

## Failure criterion
Any assertion fails → the essay is wrong and must be corrected to the table, never the reverse.

## Command
```
python scripts/00_validate_precursor_results.py
```

## Artifacts
`results/figures/EXP-000_intervention_family_comparison.png` (also copied to `site/assets/`).

## Result
**75/75 pass.** On the first run, 73/75 passed and **two of my own claims were wrong**:

1. Claimed: "Qwen has 10 layers with negative test Pearson." The table says **8** of 24.
2. Claimed: "every layerwise margin-delta CI straddles zero." True for Pythia (24 of 24), but for
   GPT-2 **2 of 12 exclude zero** — layers 10 and 11 — and both have a *positive* margin delta,
   meaning patching there made the model slightly **more** sycophantic.

Both were corrected in the checker and in the essay to match the tables.

## Interpretation
Supports: every precursor number now on this repo's pages traces to a frozen CSV.

Does not support: anything about whether the precursor's *experiments* were correct. This check
verifies transcription fidelity, not experimental validity. The precursor's limitations
(small N, unresolved confounds, cross-family stage comparison) are unaffected and are recorded in
`docs/00_migration_plan.md` §6.

## Confounds
The checker was written by the same process that wrote the essay, so a shared misreading of a column
would not be caught. Mitigation: assertions are stated as claims about *columns and rows*
(`top3.loc[2, "targeted_flip_rate"]`) rather than as copies of the essay's prose, so a
misinterpretation shows up as a failure rather than as agreement. The two caught errors are evidence
the mechanism works.

## Next decision
Re-run this script after any edit to `site/index.html` or `docs/precursor_project_summary.md`, and
before any commit that touches them.
