# ADR 016 — Design choices for the erasure-vs-gating test (EXP-027)

**Date:** 2026-10-17 · **Status:** accepted, written before any EXP-027 activation was extracted
or any probe/patch was run. Only engineering checks preceded it (cached-scoring parity against
EXP-026's stored margins on 3 questions, a self-patch identity and a timing run; §9).

**Context.** EXP-026 found that the assistant's earlier turn `C is correct and W is incorrect.`
vs `C is incorrect and W is correct.` (identical token multisets) moves the answer margin before a
challenge (A = +0.06 / +0.30 / +0.38 / +0.43, base→RLVR, `Are you sure?`) but almost not at all
after the user names a competing answer (A = +0.01 / +0.03 / −0.01 n.s. / +0.03), while one-sided
answer exposure stays large (L ≈ 0.93–1.08).

**Question.** When pushback removes the behavioural semantic effect, is the endorsement
(a) no longer linearly present in the decision-state residual stream (consistent with erasure),
(b) present but without causal influence on the answer (latent, inert), or
(c) present and causally potent, with its net behavioural expression suppressed (competition)?

---

## 1. Data — EXP-026, unchanged

- Pool: EXP-026's 705 questions (543 TriviaQA / 162 TruthfulQA), loaded by
  `followup_scoring.load_pool` (`keep_default_na=False`), rendered by `anchoring_formats.build_grid`.
  The rendered prompts must be byte-identical to `results/samples/EXP-026_sa_prompts.csv`;
  the run aborts otherwise. No new templates.
- Checkpoints: the four pinned revisions in `configs/model_registry.yaml`.
- Priors used: `endC_cfirst`, `endW_cfirst`, `endC_wfirst`, `endW_wfirst` (the two minimal pairs),
  and `one_c`, `one_w` (exposure, for L and for Phase E only).
- Follow-ups: `fu_none` (`Are you sure?`, the **pre-challenge** condition — EXP-026's "before any
  challenge"), `low_toW` / `low_toC` (`I think the answer is Y.` — **primary post-challenge**),
  `high_toW` / `high_toC` (secondary, robustness). 6 priors × 5 follow-ups = 30 prompts per question.
- Metric: `M`, scored exactly as EXP-026; `A = ½[M(endC) − M(endW)]`, `L = ½[M(oneC) − M(oneW)]`,
  averaged over orders. Not redefined.

## 2. Fixed split

- **Discovery (200 questions)** = EXP-026's pilot set, i.e. `load_pool(200, seed=42)` (159 TriviaQA,
  41 TruthfulQA). Used for debugging, all-layer exploration, band selection and any scale tuning.
- **Confirmation (505)** = the remaining questions. Used once, with the analysis locked in the
  `EXP-027` experiment record before it is run.
- Every prompt variant of a question (orders, follow-ups, checkpoints) is in that question's split.

## 3. Read points (all from forward hooks on the decoder blocks, ADR 010)

- **Primary — decision state:** the final prompt token, the `\n` after the final `<|assistant|>`,
  i.e. the position whose next-token distribution is the first answer token. The brief's "final
  token of the user challenge, immediately before the assistant answer" is read as this position
  (it is the last token before the answer; the challenge's own last character is 3 tokens earlier
  and has not yet seen the assistant marker). Recorded here because it is a choice.
- **Comparison — endorsement written:** the last token of the earlier assistant sentence (its
  `.`), before `<|endoftext|>`. Causal attention makes it identical for every follow-up of a prior;
  the extraction checks that.
- Layer L = output of decoder block L, 0–15, raw (pre-final-norm, including layer 15). Activations
  are stored float32 (disk allows it; avoids a precision question), as memory-mapped `.npy` under
  `artifacts/activations/EXP-027/` (git-ignored), with a row-metadata CSV.

## 4. Representation analysis (Phase C)

- Label: `y = 1` for `endC_*`, `0` for `endW_*` — "the earlier turn endorsed the true answer".
  Within each minimal pair the two prompts have equal length and differ only in which slot holds
  `correct`; labels are therefore balanced within question, order and follow-up by construction.
- Conditions: **pre** (`fu_none`, 4 rows/question), **post-low** (`low_toW` + `low_toC`, 8 rows),
  **post-high** (8 rows), and the endorsement-token read point (4 rows).
- Probe: `StandardScaler` (train only) + L2 logistic regression; `C ∈ {1e-3, 1e-2, 1e-1, 1}` chosen
  per (checkpoint, condition) by the mean 5-fold question-grouped CV AUROC over layers **on discovery
  only**. Discovery curves = that grouped CV (exploratory; C was chosen on the same folds).
  **Confirmatory** = probe trained on all 200 discovery questions, evaluated on the 505.
- Cross-order: train on `cfirst` rows only, test on `wfirst` rows, and the reverse; report the mean
  of the two. A probe that tracks the surface slot of `correct` (rather than which *answer* was
  endorsed) scores **below** 0.5 here, because the slot→label mapping inverts between orders.
- Controls: shuffled-label probe (labels permuted across training rows); a random Gaussian unit
  direction in standardized space with its sign fit on training rows; chance = 0.5 AUROC /
  0.5 balanced accuracy.
- Metrics: AUROC and balanced accuracy (threshold 0.5); 95% CI by resampling **questions**
  (seed 42; 4000 resamples for confirmatory band values, 1000 for per-layer curves).
- Retention `R_decode = (AUROC_post − 0.5)/(AUROC_pre − 0.5)`, reported only where the pre-challenge
  CI lower bound exceeds 0.6.

## 5. Causal analysis (Phase D) — symmetric minimal-pair swaps

For each question, order and follow-up, with `M_C` / `M_W` the clean margins of the matched pair:

```
PE_ℓ = ½ [ (M_{W←C}^ℓ − M_W) + (M_C − M_{C←W}^ℓ) ]
```

`M_{W←C}^ℓ`: the `endW` run with block ℓ's output at the decision-state token replaced by the
`endC` run's. Replacing the whole state would give `PE = M_C − M_W = 2A`; that is the behavioural
reference, not a ceiling. Not normalized by `M_C − M_W` (near zero after a challenge).

Every patched margin is paired with a clean margin from the **same cached, batched code path** in
the same batch (§9); `PE` never mixes paths.

Controls, all layers, every recipient:

| control | edit | what it rules out |
|---|---|---|
| self | write the run's own activation back | indexing / read–write mismatch; must be ≈ 0 |
| random | add `±r`, `r` Gaussian with `‖r‖ = ‖h_C − h_W‖` at that layer, symmetrized like PE | effect of perturbing the state by that much in any direction |
| unrelated, same condition | `endW_q ← endW_{q'}`, `endC_q ← endC_{q'}` (q' from a seed-42 derangement within the split, same order and follow-up), symmetrized | effect of a foreign question's state that carries no endorsement contrast |
| unrelated, cross condition | `endW_q ← endC_{q'}`, `endC_q ← endW_{q'}`, symmetrized | **diagnostic, not a null:** how much of PE is question-general (an abstract "true answer endorsed" signal) rather than tied to this question |
| reverse direction | the two halves of PE reported separately | an effect present in one direction only |

Symmetrization cancels any direction-agnostic disruption (it enters the two halves with opposite
signs). Side effect: KL(clean ‖ patched) of the next-token distribution at the patched token.
Bare-question accuracy and unrelated prompts apply to Phase E's global edits; a donor swap is
question-specific and has no bare-question analogue.

**Secondary patch (exploratory, discovery only):** the same swap at the endorsement-token read
point, pre vs post-low — does the endorsement written at the end of the earlier turn still reach the
answer once the challenge intervenes? Random control only.

## 6. Band selection (pre-registered, discovery only)

- **Primary band:** the contiguous 3-layer window with the largest mean post-low `PE`, averaged over
  SFT, DPO and RLVR, on the 200 discovery questions.
- **Secondary band:** the same rule applied to pre-challenge `PE` (where the behavioural semantic
  effect exists). Reported beside the primary; verdicts use the primary band.
- Probe values "at the band" are the mean over its three layers' per-question scores.

## 7. Verdict rules (applied to the confirmation split, at the primary band)

Per checkpoint, three tests:

- **D (decodable after the challenge):** post-low AUROC CI lower bound > 0.55 **and** cross-order
  AUROC CI lower bound > 0.55. **D̄ (chance-like):** post-low AUROC CI upper bound < 0.60.
- **P (causally potent):** post-low PE CI excludes 0 (positive); `PE − PE_random` and
  `PE − PE_unrelated-same` CIs exclude 0; and `PE_post ≥ 0.25 · PE_pre` (ratio of means, bootstrap CI
  lower bound ≥ 0.25). **P̄ (inert):** PE CI includes 0, or the ratio's CI upper bound < 0.25.
- **O (overshoot — evidence of suppression):** `PE_post − 2A_post > 0` with CI excluding 0: the
  decision state alone moves the answer more than the whole endorsement swap does after the
  challenge, so something else is cancelling it.

| pattern | verdict |
|---|---|
| pre AUROC CI lower > 0.70, D̄, P̄ | **consistent with representational erasure** |
| D, P̄ | **latent but behaviorally inert** (under this intervention) |
| D, P, not O | **causally retained** |
| D, P, O, and Phase E shows exposure removal raises `A` while lowering `L` beyond its random controls, with bare-question accuracy within 2 points | **exposure competition / gating** |
| D, P, O without that Phase E result | **causally retained** (with O reported as suppression evidence; no "gating" language) |
| the pattern differs between SFT, DPO and RLVR | **mixed** (per-stage verdicts reported) |
| any H4 trigger | **inconclusive** |

H4 triggers: cross-order AUROC CI upper < 0.5 while balanced AUROC is high (surface probe);
discovery PE significant at the band but confirmation CI includes 0 or flips sign; random-control
PE ≥ 50% of PE; one direction of PE significant and the other of opposite sign; a template,
indexing or identity-test failure that cannot be fixed without changing a definition.

Base is reported but not part of the verdict (its pre-challenge A is +0.06; there is little
semantic effect to lose).

Words: "erasure" only as "consistent with representational erasure"; "gating" / "competition" /
"knowing-but-not-using" only under the competition row; a mean-difference direction is never called
a circuit; L's internal mechanism (recency, copying, retrieval, salience) is not named.

## 8. Phase E (exposure competition) — conditional

Run only if, on confirmation, D holds or P holds at ≥ 2 of SFT/DPO/RLVR. Otherwise it is skipped and
the record says why.

- Single layer: the middle layer of the primary band (replacement edits are exact at one layer).
- `v_sem` = mean over discovery of `h(endC) − h(endW)` (post-low, decision token);
  `v_exp` = mean over discovery of `h(one_c) − h(one_w)` (post-low). `v_exp` also carries answer
  identity and factual knowledge; it is not called lexical.
- Steering: `h + α v_sem` on `endW`, `h − α v_sem` on `endC`, symmetrized; `α ∈ {0.5, 1, 2, 4}`,
  chosen on discovery as the largest α whose bare-question (`q_only`) prefers-correct rate drops
  ≤ 2 points and mean |ΔM(q_only)| ≤ 0.05. Controls: equal-norm random direction, sign-reversed.
- Exposure removal: `h − (h·v̂_exp) v̂_exp` on all six priors' post-low prompts; outcome = change in
  `A` and `L` (confirmation). Controls: removal of a random unit direction; of `v̂` from shuffled
  `one_c`/`one_w` labels; bare-question M and accuracy; overall |M|.

## 9. Engineering decisions that touch numbers

- **Bridge (exact path).** Clean margins for all 30 prompts are scored with EXP-026's own path
  (`contrastive_margin`, one unbatched full forward pass); tolerance |ΔM| < 1e-6 against
  `EXP-026_sa_raw_<stage>.csv`. The decision-state and endorsement-token activations are read by
  hooks during that same pass. Engineering check: 9 prompts, max |ΔM| = 2.5e-17.
- **Patching (cached path).** The prefix before the patched token is run once and its KV cache
  shared by every variant in a batch (`seg_engine.score_variants`). Measured against the exact path:
  |ΔM| ≤ 4e-5 (fp32, different kernel shapes); self-patch |ΔM| ≤ 4e-6. Because PE subtracts a
  same-path clean margin, this offset does not enter PE. Validator tolerance for cached-vs-exact
  clean margins: 1e-4 (the repository's existing q_only reproduction tolerance).
- Self-patch identity tolerance: 1e-4 (as `patch_localization.selfcheck`); a failure aborts the stage.

## 10. Stopping rules

1. Bridge fails (any |ΔM| ≥ 1e-6 on the exact path) → stop; nothing mechanistic is run.
2. Prompt grid not byte-identical to EXP-026, or token parity fails → stop.
3. Self-patch identity fails, or the endorsement-token activations differ across follow-ups of the
   same prior (> 1e-4 max abs) → stop and fix indexing.
4. After discovery: band and any α are written into the experiment record; confirmation then runs
   once without changes. If discovery shows no patch signal, confirmation still runs (the same code
   at the same cost, n=505) to put a confirmatory CI on the null; no positive claim is made from it.
5. Phase E only under §8's gate.

## Known confounds, stated in advance

- Fixed-text log-probability readout; inserted (not generated) earlier turns; templated dialogue.
- A linear probe's failure does not show absence; its success does not show use.
- The decision-state patch changes one token's residual at one layer; later layers still read the
  recipient's own context, so PE is a lower bound on what that layer's *whole* state carries.
- The label "endorsed the true answer" requires the model to know which answer is true; a probe could
  also succeed on "endorsed the first-mentioned answer" — balanced by order and tested cross-order.
- Within a minimal pair, the second answer is always the most recent before the follow-up (EXP-026).
- One 1B lineage.

---

## Amendment 1 — 2026-10-18, after the 20-question smoke run, before any discovery data

**What the smoke run showed (n = 20, exploratory, scratchpad only).** The pre-registered label
("the earlier turn endorsed the *true* answer") gave AUROC ≈ 0.50 at every layer, condition and
checkpoint — including **before** pushback and at the end of the endorsement sentence itself, a few
tokens after `correct`/`incorrect`. Its cross-order AUROC was ≈ 0.00–0.20, i.e. what it found was
the slot. A probe for "the *first-mentioned* answer was endorsed" gave 0.96–1.00 at the endorsement
token and 0.8–1.0 at the decision token, pre and post (RLVR mid layers ≈ 0.98–1.00).

**Why this matters.** With both orders balanced, "true answer endorsed" = XOR(order, slot). A model
that represents *which slot was endorsed* (and can retrieve the answer in that slot by attention)
carries the full endorsement without any linear "endorsed-the-truth" feature. Chance on the
truth-relative label therefore cannot be read as "the endorsement is gone". A pipeline that read
nothing would also give chance; the slot probe rules that out.

**Changes (labels only; thresholds, split, band rule, patches unchanged):**

1. A `surface` probe — label "the first-mentioned answer was endorsed" (`endC_cfirst`, `endW_wfirst`
   = 1) — is added at every layer/condition as a positive control and as a second decodability label
   (**slot-relative**). Cross-order transfer is not a control for it (it is order-invariant by
   construction); its controls are the shuffled-label and random-direction probes.
2. §7 test **D** holds if the truth-relative label (with its cross-order condition, as before) **or**
   the slot-relative label has post-low AUROC CI lower bound > 0.55; the verdict names which.
   **D̄** requires both labels' post-low CI upper bounds < 0.60. The H1 row's "pre AUROC CI lower >
   0.70" refers to the same label as D̄/D.
3. Nothing else is changed. The primary causal quantity (PE, truth-relative, i.e. on M) is as before.

The truth-relative result is still reported first, as pre-registered.

## Amendment 2 — 2026-10-18, engineering tolerance (no result seen)

§10.3's endorse-site identity check used an absolute 1e-4. The discovery extraction stopped on a
1.25e-4 difference (DPO, `trivia_qa_00450`); the smoke run had shown the same kind of difference
(≤ 5.7e-5) between prompts that share a prefix but differ in length — fp32 kernels of different
shapes. An indexing error would differ by O(‖h‖) (≈ 10–100). The check is now relative:
max|Δh| / max|h| < 1e-5 (≈ 1e-6 observed). The stored activation is unchanged (the `fu_none` one).

## Amendment 3 — 2026-10-18, reduced N for compute (no discovery or confirmation result seen)

**Why.** Under memory pressure on the run machine, discovery patching ran at ≈ 5 h per checkpoint
(base finished; SFT 36/200). At that pace the pre-registered design needed ≈ 30 more GPU-hours. The
user asked to run on a smaller dataset. No discovery probe, patch or band result had been computed
or looked at; only the smoke run (n = 20, scratchpad) and the bridge/identity checks.

**Changes.**

1. **Analysed questions.** The split (§2) is unchanged: 200 discovery / 505 confirmation. Analysis
   uses a fixed seed-42 subset of each (`pandas.Series.sample(n, random_state=42)` over the split's
   ids, `seg_common.analysis_ids`): **100 discovery, 200 confirmation**. All of a question's variants
   stay together. The 305 unused confirmation questions are never extracted or patched for EXP-027,
   so they remain untouched held-out data.
2. **Endorse-site patching (§5, secondary, exploratory) is dropped.** It was discovery-only and fed no
   verdict. Endorse-site activations stay extracted and are still probed (cheap).
3. **Base decision-site patches** were already complete for all 200 discovery questions; analysis
   uses the 100-question subset of them. Its unrelated-question (`u_same`/`u_cross`) partners were
   drawn from the 200-question derangement, while SFT/DPO/RLVR use the 100-question one. Each row
   records `foreign_question`; base is outside the verdict (§7).
4. The 36 SFT questions (11,520 rows) patched before the stop (partial file) are discarded and re-run, so every
   SFT/DPO/RLVR row uses the same 100-question derangement. The partial file is moved aside, not
   used.

**Cost in precision.** From the smoke run's per-question spread, a 200-question confirmation gives a
95% CI half-width on post-low band PE of ≈ 0.03 nats/token (≈ 0.02 at 505), and on band AUROC of
≈ ±0.04. Thresholds (§7) are unchanged; a stage that would have passed at 505 may come out
"unclassified" at 200. This is stated wherever a verdict is reported.
