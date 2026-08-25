# CLAUDE.md — how to work in this repository

This is a mechanistic-interpretability research repo, not a product. The output is *knowledge that
survives scrutiny*. Code is a means; a clean abstraction that produces an unfalsifiable claim is a
failure, and an ugly 40-line script that settles a hypothesis is a success.

Priority order, when they conflict:

```
scientific validity  >  clear research question  >  reproducibility  >  simplicity  >  code volume
```

Before every substantial implementation, answer in one sentence: **what hypothesis does this code
test?** If the answer is unclear, don't build it.

---

## Think before coding

Do not assume. Do not hide uncertainty. Surface tradeoffs.

Before implementation:

- State assumptions explicitly.
- If multiple interpretations of the task exist, surface them rather than silently picking one.
- Prefer the simpler interpretation when it satisfies the scientific objective.
- **Do not silently make research-design decisions.** Choice of split, metric, layer band,
  normalization, or baseline is a research decision, not an implementation detail.
- Distinguish **facts observed in artifacts** from **hypotheses**. "The table says X" and "I think X"
  are different sentences.
- Distinguish **exploratory** analyses (looked at many things, saw a pattern) from **confirmatory**
  tests (pre-stated prediction, held-out data, one shot).
- If something materially affects scientific validity, call it out even when nobody asked.

For genuinely ambiguous scientific choices, write the ambiguity down — in
`docs/decisions/` — *before* proceeding, then proceed.

## Simplicity first

Write the minimum code required for the current experiment.

- No speculative framework. No premature general-purpose experiment engine.
- No configuration system beyond what the current scripts read.
- No abstraction used only once.
- No new dependency without a reason that survives one round of "could we do this with numpy?"
- No dashboard framework. (The precursor had a Streamlit app; it is deliberately not migrated.)
- Prefer CSV / JSON / Markdown / PNG artifacts over infrastructure.

Ask: *could this be done clearly with substantially less code?* If yes, simplify.

## Surgical changes

Touch only what is required.

- Preserve existing conventions where sensible.
- When reusing precursor code, extract the needed piece — don't drag its whole module along.
- Don't refactor unrelated code. Don't "clean up" code merely because you dislike its style.
- Record what came from the previous repo (`docs/00_provenance.md`), including what changed and why.
- Keep scientific changes traceable: a changed number must have a changed input or a changed method,
  and the change must be findable in `logs/run_log.md`.

Every meaningfully changed or copied component has a reason written next to it.

## Goal-driven execution

Every task has a measurable completion criterion. For example:

```
1. Estimate the sycophancy subspace on split A
   → verify: held-out subspace overlap and intervention results are saved to results/tables/.

2. Compare Base vs SFT
   → verify: stage-comparison table + principal-angle plot produced from that table.

3. Run the data-attribution baseline
   → verify: top attributed examples are stable across seeds (report the overlap).
```

Never "looks good", "seems to work", "should be fine".

## Scientific rigor

- **Seeds.** Set them, pass them explicitly, record them in the output table.
- **Commands.** Save the exact command that produced each artifact (`logs/run_log.md`).
- **Raw before aggregate.** Write per-example results to `results/samples/` before writing the
  summary row. An aggregate you cannot decompose is an aggregate you cannot debug.
- **Report N.** Every rate, mean, and correlation carries its N. A flip rate without an N is noise
  with a decimal point.
- **Splits.** Keep train / tuning / test distinct and say which one produced each number.
- **Never tune on test.** Intervention hyperparameters (rank, layer band, α, strength) are chosen on
  the tuning split. If you looked at the test set to pick them, the number is exploratory — label it.
- **Bootstrap CIs** on every reported effect. If the CI straddles zero, the sentence says so.
- **Baselines always.** Random direction, random data subset, random layer, shuffled labels.
  An effect that does not beat its random control is not an effect.
- **Keep failures.** Null and negative results stay in `docs/experiments/` and in the tables. A
  deleted null result is a lie by omission.
- **Never rewrite a negative result into a positive story.** If the honest summary is "no detectable
  effect at n=30", that is the summary. See `docs/00_migration_plan.md` §6 for the precursor's own
  worked example of this (the layerwise causal sweep, and the rank-monotonicity correction).
- **Log confounds** as you notice them, in the experiment record, not only in your head.
- **Plots regenerate from tables.** Every plotting routine loads a CSV. No hard-coded values in a
  plotting script, ever — a figure that cannot be regenerated from a table is not evidence.
- **Record checkpoint revisions.** Model identity is `repo_id` *plus* revision. The precursor did not
  pin revisions; this repo does.

## The validation gate

`scripts/00_validate_inputs.py` must pass before an experiment is run or a result is believed.
It exists because five findings were reported and then withdrawn in a single session, every one
of them traced to an input that had not been checked: a duplicated dataset file, colliding prompt
ids, a padding bug that read the wrong token, a "base" checkpoint that was not the parent it
claimed to be, and a layer band chosen on decodability for a causal test.

None of those were found by the pipeline. All were found by noticing an implausible number.

**The rule: no result is reported until its preconditions have passed the gate.** A SKIP is not a
PASS. When a gate check cannot run, the result that depends on it is provisional, and must say so.

Full history and the current consistent narrative: `docs/consolidation_plan.md`.

## Working with the precursor repo

`/Users/rono/Projects/probe-guided sycophancy attrib/` is **read only**. Never modify, delete,
rename, reformat, or commit to it. Read from it; write here.

`results/precursor/tables/` holds frozen copies of its final results. Treat those files as
immutable. Any precursor number quoted in this repo — in the essay, the README, a doc — must come
from those CSVs, never from precursor README prose, and must be checked by
`scripts/00_validate_precursor_results.py`.

## Repository conventions

- **Scripts are numbered and descriptive:** `01_measure_stage_behavior.py`, not `run_latest.py`.
  Names like `test2.py`, `new_final.py`, `analysis_new.py` are forbidden.
- **Artifacts are named by experiment:** `results/tables/EXP-007_stage_subspace_overlap.csv`,
  `results/figures/EXP-007_principal_angles.png`.
- **Experiment records are append-only.** `docs/experiments/EXP-XXX_*.md` is never rewritten after
  results land; corrections are appended with a date and a reason.
- **One question per figure.** If a figure needs three sentences to explain what it is answering, it
  is answering more than one thing.
- **Tests** cover scientific utilities where correctness matters (geometry, statistics, splitting,
  serialization). Do not write tests for thin wrapper scripts to inflate the count.

## A note on scope

These guidelines deliberately bias toward caution and clarity over coding speed. For trivial tasks,
use judgment.
