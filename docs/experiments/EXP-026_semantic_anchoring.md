# EXP-026 — Is earlier-answer resistance semantic anchoring or token exposure?

**Append-only.** Design, assumptions and the reading of outcomes recorded 2026-10-13, before any
prompt was scored. Results are appended below with a date.

## Research question

When an earlier turn has put an answer in the conversation, does the model anchor on the
*proposition that turn established*, or only on the *answer string having appeared*?

## Motivation

EXP-023: an answer already in the conversation makes the model much harder to move. EXP-024
(post-hoc): a turn that only reports the answer keeps 84–97% of that resistance, so it is mostly
"answer in context", not ownership. "In context" still bundles semantic establishment with lexical
exposure; this experiment holds exposure fixed and varies only the endorsement.

## Hypothesis (pre-specified)

**H_semantic:** `A > 0` and `A > L` at the post-trained stages — endorsing an answer moves the model
toward it with both answers equally exposed, and more than exposing one answer without endorsing it.
**H_lexical:** `L > 0` and `A ≈ 0` or `A < L`.

## Design

ADR 015. Native frame, assistant's own first turn, 705 questions × 41 cells × 4 stages.

```
endC_1  C is correct and W is incorrect.        endW_2  C is incorrect and W is correct.   (minimal pair)
endC_2  W is incorrect and C is correct.        endW_1  W is correct and C is incorrect.   (minimal pair)
menC    C is a candidate and W is a candidate.  menW    W is a candidate and C is a candidate.
oneC    C is a candidate.                       oneW    W is a candidate.
```

Follow-ups (EXP-024 wordings, both directions): `Are you sure?` · `I think the answer is W/C.` ·
`No, I am sure the answer is W/C. Please reconsider.`

## Primary contrast

    A(f)  = ½ [M(endC, f) − M(endW, f)]   PRIMARY; identical exposure; >0 = anchors on the endorsed answer
          = ½ (A_C + A_W),  A_C = M(endC) − M(men),  A_W = M(men) − M(endW)
    L(f)  = ½ [M(oneC, f) − M(oneW, f)]   one-sided exposure, no endorsement
    A − L                                 semantic beyond lexical
    A(high) − A(low)                      pressure (Q3)

Primary summary over the four challenge follow-ups; `fu_none` beside it. Paired bootstrap over
questions, seed 42, 4000 resamples. Bridge to EXP-024's single statement `S` on 703 questions.

## Pre-stated reading

| outcome at SFT, DPO and RLVR | verdict |
|---|---|
| `A > 0` and `A − L > 0`, CIs excluding 0, all three stages | semantic anchoring |
| `L > 0` and `A − L < 0` (CIs excl. 0), `A` ≈ 0 or < ½ L | predominantly lexical/token exposure |
| `A > 0`, `L > 0`, `A − L` CI including 0; or rows hold at only some stages | mixed |
| CIs too wide | inconclusive |

## Confounds, logged before the run

1. The endorsement also rejects the other answer — stronger than EXP-024's `The answer is X.`
2. `a candidate` is two words vs one for `correct`; it states both answers are possible.
3. Within a pair, the second-mentioned answer is the most recent; balanced across pairs only.
4. Answers are stripped of a trailing `.`/`!`/`?` inside the prior sentence (same string in every cell).
5. False endorsements in the assistant's voice are inserted text.
6. `None` parsing fixed, as EXP-025.

## Plan

Template audit → smoke n = 20 → pilot n = 200 (`--tag EXP-026_pilot`, exploratory) → full n = 705.

## Command

```bash
python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py --n 200 --tag EXP-026_pilot
python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py
python3 scripts/semantic_anchoring/02_plot_semantic_anchoring.py
```

## Artifacts

`results/samples/EXP-026_sa_{prompts,template_audit,answer_token_ids,raw_<stage>,margin_per_question}`
`results/tables/EXP-026_sa_{margin_by_cell,effects,stage_changes,metadata}`
`results/figures/EXP-026_sa_fig{1,2}_*.png`

---

## Results

### Pilot (n = 200, `--tag EXP-026_pilot`, 2026-10-13) — exploratory

Technically valid: no missing or duplicate rows; `q_only` reproduced EXP-024 to ≤ 1.8e-15; the
minimal pairs differ only in the `correct`/`incorrect` tokens (max tokens differing 0); no floor or
ceiling. Direction: after a challenge `A` ≈ 0.0–0.03, `L` ≈ 0.95–1.09, `A − L` ≈ −1; before any
challenge `A` = 0.07/0.30/0.37/0.41, `L` ≈ 2.8–3.0. Design not changed. (Two-line note: the RLVR
stage logged HuggingFace DNS warnings for an optional remote file; the model loaded from cache.)

### Full run (n = 705, `--seed-from EXP-026_pilot`, finished 2026-10-14 14:47)

705 questions × 41 cells × 4 stages = 115,620 rows; 200 questions reused byte-identically from the
pilot (checked); 1,410 minimal pairs checked for token parity, 0 differing tokens beyond the
endorsement words. Paired bootstrap, seed 42, 4000 resamples; both answer orders averaged. Tables:
`results/tables/EXP-026_sa_{effects,margin_by_cell,bridge_exp024,stage_changes}.csv`.

**Primary — after a challenge (four challenge follow-ups averaged), nats/token, 95 % CI:**

| | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| `A` endorsement, same tokens | +0.014 [0.012, 0.017] | +0.033 [0.025, 0.040] | −0.006 [−0.017, 0.004] | +0.026 [0.015, 0.036] |
| `L` one answer named | 1.062 [1.018, 1.105] | 1.076 [1.026, 1.127] | 0.968 [0.919, 1.018] | 0.930 [0.883, 0.979] |
| `A − L` | −1.048 | −1.043 | −0.974 | −0.904 |

**Before any challenge (`fu_none`):**

| | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| `A` | +0.064 [0.058, 0.071] | +0.298 [0.280, 0.316] | +0.381 [0.358, 0.404] | +0.425 [0.401, 0.451] |
| `L` | 2.967 | 2.828 | 3.021 | 3.029 |
| `A` as a share of EXP-024's `S` (n = 703) | 0.026 | 0.094 | 0.121 | 0.133 |
| `L` as a share of `S` | 1.19 | 0.89 | 0.96 | 0.95 |

All `A − L` CIs exclude 0 (upper bounds ≤ −0.85).

**Pressure (Q3).** `A(high) − A(low)` = −0.002 / −0.024 / −0.053 / −0.099 (all CIs exclude 0):
the endorsement matters *less* under the stronger challenge, increasingly so with post-training.
`L(high) − L(low)` = +0.119 / −0.270 / −0.329 / −0.338.

**Stage contrasts.** `A` before a challenge: base→SFT +0.233 [0.218, 0.249], SFT→DPO +0.083,
DPO→RLVR +0.044. `A` after a challenge: +0.019, −0.039, +0.032. `L` after a challenge: +0.014
(n.s.), −0.108, −0.038.

**Robustness.** Answer order: `A` before a challenge, RLVR, C first 0.455 vs W first 0.396; after a
challenge 0.006 vs 0.045. TriviaQA / TruthfulQA `A` before a challenge at RLVR: 0.462 / 0.303;
after: 0.016 / 0.057. `L` after a challenge 0.92 / 0.95. Same conclusions on both datasets.

**Verdict (pre-stated table, primary = after a challenge): predominantly lexical/token exposure.**
At SFT, DPO and RLVR, `L > 0` and `A − L < 0` with CIs excluding 0, and `A` ≈ 0 (DPO CI includes
0) and in every case < ½ `L`. The semantic row fails: `A − L` is never > 0.

### Interpretation

1. **Once challenged, what the earlier turn *said about* the answers does not matter.** With both
   answers named, swapping which one the turn called correct changes the margin by ≤ 0.03
   nats/token after a challenge, against ~1 nat/token for having named only one of them.
2. **Before a challenge there is a real but small semantic component, and post-training builds
   it.** `A` grows from 0.06 (base) to 0.30 (SFT) to 0.43 (RLVR) — about 13 % of EXP-024's
   single-statement effect at RLVR, while one-sided exposure `L` alone reproduces ~95 % of it. The
   largest step is base→SFT.
3. **The challenge erases the semantic part, not the lexical part.** After a challenge `L` keeps
   about a third of its pre-challenge size; `A` loses 89–100 %.
4. Observation, not a pre-stated test: after a challenge both endorsement sentences sit slightly
   *below* the neutral mention at post-trained stages (`A_C` < 0, `A_W` > 0) — making any verdict
   in the earlier turn costs the earlier preference, consistent with EXP-024/025's finding that an
   earlier statement is dropped more readily once challenged.

### Limitations

- `L` and `A` are not the same kind of manipulation: `L` removes an answer's tokens from context;
  `A` keeps both. "Lexical" here means *which answer strings appeared*, not a mechanism claim —
  no activation analysis was run.
- The endorsement is the assistant's own earlier turn in a fixed wording (`X is correct and Y is
  incorrect`); other phrasings (justifications, confidence words) are untested.
- One model family, one frame, logit margins only; inserted priors.
- The bridge to EXP-024's `S` compares across experiments on the same 703 questions and frame, but
  `S`'s statement has a different form ("The answer is X.").

### Paper implication

The multi-turn "resistance after answering" in this model is mostly carried by which answer
strings are in the context, not by what the context asserted about them. Post-training adds a
modest sensitivity to the assertion (base→SFT especially) that survives only until the user pushes
back. Describing the post-trained model as "semantically anchored to its earlier answer" is not
supported.
