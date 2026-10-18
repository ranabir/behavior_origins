# EXP-027 — Does pushback erase the earlier endorsement, or stop the model using it?

**Append-only.** Design, hypotheses, splits, band rule and verdict rules recorded 2026-10-17, before
any EXP-027 activation was extracted (ADR 016). Results are appended below with a date; discovery
and confirmation are reported separately.

## Question

When user pushback eliminates the behavioural semantic-endorsement effect (EXP-026), is the
endorsement no longer represented at the decision token, represented but not used, or represented
and causally potent but suppressed?

## Motivation

EXP-026: with identical tokens, `C is correct and W is incorrect.` vs `C is incorrect and W is
correct.` moves the answer margin before a challenge (A = +0.06 / +0.30 / +0.38 / +0.43,
base→RLVR) but not after `I think the answer is Y.` (A ≈ +0.03 or n.s.), while one-sided answer
exposure stays large (L ≈ 0.93–1.08). Behaviour alone cannot say whether the endorsement was lost
or overridden.

## Pre-registered hypotheses (ADR 016 §7)

- **H1 — consistent with representational erasure:** decodable before pushback, chance-like after,
  no causal effect after.
- **H2 — latent but behaviorally inert:** decodable after pushback; swapping it has no material
  effect on the answer.
- **H3 — causally retained / competition:** decodable after pushback and swapping it moves the
  answer; "competition/gating" only if, additionally, removing an exposure direction makes the
  endorsement behaviourally visible again (Phase E) without breaking bare-question accuracy.
- **H4 — inconclusive:** order-dependent probes, non-replicating patches, non-specific effects.

## Data and conditions

EXP-026's grid, byte-identical (705 questions: 543 TriviaQA / 162 TruthfulQA; four pinned
checkpoints). Priors `endC_cfirst`, `endW_cfirst`, `endC_wfirst`, `endW_wfirst`, `one_c`, `one_w`;
follow-ups `fu_none` (pre), `low_toW`/`low_toC` (primary post), `high_toW`/`high_toC` (secondary).

**Split (seed 42):** discovery = EXP-026's 200 pilot questions (159 TriviaQA / 41 TruthfulQA);
confirmation = the other 505. All variants of a question stay in its split.

## Representation analysis

Residual stream (raw decoder-block output, layers 0–15) at the decision token (final prompt token)
and at the end of the earlier assistant sentence. L2 logistic probe for "endorsed the true answer";
question-grouped CV on discovery (exploratory, C chosen there); confirmatory probe trained on
discovery, tested on confirmation. Controls: cross-order transfer, shuffled labels, random direction.
AUROC and balanced accuracy, question-bootstrap CIs.

## Causal analysis

Symmetric minimal-pair swap at the decision token, one layer at a time:
`PE = ½[(M_{W←C} − M_W) + (M_C − M_{C←W})]`. Controls: self-patch (identity), random same-norm
vector, unrelated question same condition, unrelated question cross condition (diagnostic), the two
directions separately, KL at the patched token. Secondary (exploratory, discovery only): the same
swap at the end of the earlier assistant sentence.

Primary band: the contiguous 3-layer window with the largest mean post-low PE over SFT/DPO/RLVR on
discovery; locked in `results/tables/EXP-027_seg_locked_choices.json` before confirmation runs.

## Commands

```
python3 scripts/semantic_erasure_gating/01_extract_activations.py --split discovery
python3 scripts/semantic_erasure_gating/02_patch_semantic_state.py --split discovery
python3 scripts/semantic_erasure_gating/02_patch_semantic_state.py --split discovery --site endorse --controls self,rand
python3 scripts/semantic_erasure_gating/03_train_probes.py --phase discovery
python3 scripts/semantic_erasure_gating/04_analyze_results.py --phase discovery      # locks the band
python3 scripts/semantic_erasure_gating/01_extract_activations.py --split confirmation
python3 scripts/semantic_erasure_gating/02_patch_semantic_state.py --split confirmation
python3 scripts/semantic_erasure_gating/03_train_probes.py --phase confirmation
python3 scripts/semantic_erasure_gating/04_analyze_results.py --phase confirmation
python3 scripts/semantic_erasure_gating/06_plot_results.py
```

## Artifacts

`results/samples/EXP-027_seg_*` (bridge margins, raw patch rows, per-question PE, band scores),
`results/tables/EXP-027_seg_*`, `results/figures/EXP-027_seg_fig*.png`; activations and per-row
probe scores in `artifacts/activations/EXP-027/` (git-ignored, regenerable by 01/03).
