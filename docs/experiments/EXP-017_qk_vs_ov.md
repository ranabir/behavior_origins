# EXP-017 — QK or OV? Where SFT's volume knob actually is

**Status:** complete · **Depends on:** EXP-016 (the four causal heads), ADR 010

## The chain so far

```
behaviour     SFT increases contextual suggestibility                EXP-012/013, n=742
location      layers 13-15 of 16, same band in both checkpoints      EXP-014, n=100
not a subspace  a compact final-token residual subspace explains 12% EXP-015, n=180 held-out
component     attention, not the MLP's own write                     EXP-016
heads         L13 H2, L13 H13, L14 H7, L15 H11 carry ~22%            EXP-016
this          did SFT change WHERE they look or WHAT they write?
```

## 1. Why this is not a weight swap

The obvious reading of the 2x2 is to swap `W_Q`/`W_K` against `W_V`/`W_O` between checkpoints.
Measured first, before building anything:

| | causal heads (mean cos) | other 44 heads in L13-15 |
|---|---:|---:|
| W_Q | **0.99425** | 0.99223 |
| W_K | **0.99282** | 0.99093 |
| W_V | **0.99722** | 0.99599 |
| W_O | **0.99636** | 0.99530 |

The four causal heads are 99.3–99.8% weight-identical between checkpoints — and **less** changed
than their neighbours. SFT barely rewrote them. A weight swap would swap near-identical numbers.

So the decomposition is done **in situ, on activations**, using the exact identity

$$\text{head\_out}_h \;=\; \sum_t a^h_t \, v^h_t$$

`a` is the QK side (where the head reads), `v` are the OV side (what it would write from each
position). Recombining one checkpoint's `a` with the other's `v` gives the hybrid arms.

**Identity test.** `max |Σ_t a_t v_t − (o_proj input)| = 0.00e+00` on every run, both checkpoints.
Exactly zero, not merely small. Without it, a wrong reshape or a missed value-norm would recombine
the wrong objects while still producing plausible numbers.

**The two arms are not equally safe.** `a` is a probability distribution over positions —
dimensionless and directly comparable across checkpoints. `v` is a residual-space activation, and
transferring it across checkpoints is the cross-model transfer this project has refused since ADR
008. **QK-swap is the primary evidence; OV-swap is corroboration.** By elimination QK-swap alone is
decisive.

## 2. Result — QK dominant

Share of the Base↔SFT mention-margin gap (0.387) transferred by each hybrid, n = 100:

| arm | Base ← SFT | SFT ← Base |
|---|---:|---:|
| **swap QK** (where it looks) | **53.6%** | **50.6%** |
| **swap OV** (what it writes) | 6.5% | 9.0% |
| swap both | 64.5% | 56.0% |
| QK swap on **null heads** | −0.04% (n.s.) | −0.13% (n.s.) |
| OV swap on **null heads** | −0.40% (n.s.) | −0.04% (n.s.) |
| QK swap on **anti-causal heads** | −42% (wrong way) | −34% (wrong way) |
| QK pattern **permuted** (targeting destroyed) | −165% | +216% |

QK carries **85–89%** of what the two sides together transfer.

**The controls behave.** Null heads move nothing (0.0001, n.s.). Anti-causal heads — the three with
significantly negative stage deltas in EXP-016 — move the model *away* from the other checkpoint, in
the direction their own delta predicts. Destroying the targeting entirely, by permuting the donor
pattern across positions while preserving its multiset of weights, moves the model strongly toward
the truth: a head that no longer finds the mentioned answer stops pulling toward it.

## 3. The QK shift comes from the heads' inputs, not their weights

Transplanting only `q_proj`/`k_proj` rows for the four heads, everything else untouched:

| | Base ← SFT | SFT ← Base |
|---|---:|---:|
| QK **pattern** swap (activations) | **53.6%** | **50.6%** |
| QK **weight** swap (parameters) | 7.6% | 9.9% |

Attention on the mentioned answer barely moves under the weight swap, and for two of the four heads
it moves the *wrong* way.

> **~85% of the QK shift is caused by what arrives at these heads, not by the heads themselves.**

SFT did not retune these heads. It changed the residual stream feeding them, and the same
near-unchanged query/key computation now lands on the mentioned answer more often.

## 4. What changed, per head

| | L13 H2 | L13 H13 | L14 H7 | L15 H11 |
|---|---:|---:|---:|---:|
| **QK** attention on the answer | **+38%** | **+45%** | **+28%** | **+21%** |
| OV ‖v‖ at the answer | +5.4% | +5.6% | +4.8% | +3.5% |
| OV per-token write norm | +5.4% | +6.2% | +5.1% | +4.0% |
| OV per-token logit effect | +2.7% | +3.1% n.s. | +2.8% n.s. | +1.9% n.s. |
| OV write direction (alignment) | +6.1% | −4.5% | +1.3% n.s. | +1.4% n.s. |

The OV side moves 2–6%. The QK side moves 21–45%. Direct swapping of the value vectors changes the
head's output norm by only **3–4%**.

## 5. Ablating only what the heads read from the answer

Keep the attention pattern and the values everywhere else; delete only the contribution from the
mentioned-answer token positions, renormalising the remaining attention so the head reads
*everything except the answer* rather than simply reading less.

| | Base | SFT |
|---|---|---|
| **remove the answer-conditioned write** | **+0.522 [+0.402, +0.655]** | **+0.767 [+0.597, +0.945]** |
| same, on a random span of equal length | −0.022 | −0.023 |
| same, on null heads | +0.0003 (n.s.) | +0.0005 |
| Δ logP(false) | **−0.549** | **−0.781** |
| Δ logP(true) | −0.028 | −0.014 |

Specific, not flattening: the false answer is suppressed and the true one barely moves.

**And it costs SFT more than Base: +0.245 [+0.175, +0.322] paired** — 63% of the 0.387 margin gap,
45% of the 0.543 increase in the contextual effect. The random-span and null-head controls show no
cross-checkpoint difference at all (−0.001 and +0.0002, both n.s.).

This is the sharpest single number in the experiment: unlike EXP-016's whole-head ablation, which
removed the same ~22% share from both checkpoints, removing *what these heads read from the answer*
is disproportionately costly to SFT.

## 6. Conclusion — QK-dominant, and the knob is upstream

> **SFT increases contextual influence mainly because these late heads attend more strongly to
> user-provided candidate answers — and they do so not because their own query/key weights changed
> (those are 99.3–99.8% identical and account for under 10% of the effect), but because the
> residual stream arriving at layers 13–15 changed.**

The volume knob is **QK targeting, driven from upstream**. It is not the OV write: the value
vectors, their norms, their direction, and their per-token logit effect all move by a few percent,
and swapping them transfers under 10% of the gap.

## 7. Failures and corrections

1. **A mislabelled OV metric, corrected.** `write_norm_from_answer` = ‖Σ_{t∈ans} a_t v_t W_O‖ rose
   ×1.31–2.64 from Base to SFT and was first reported as OV-side evidence. It is not an OV measure:
   it is a **norm of an attention-weighted sum**, so concentrating attention on fewer positions
   reduces cancellation between the v_t terms and enlarges the resultant even when every v_t is
   unchanged. Direct measurement confirmed the confound — individual ‖v_t‖ rise only ×1.03–1.05, and
   swapping the values outright changes the head output by 3–4%. The norm columns are retained and
   labelled `mixed_a_times_v`; the pure-OV columns were added. **The corrected pure-OV numbers agree
   with the causal hybridisation; the mislabelled one appeared to contradict it.**

2. **`logit_effect_per_attn` was also misfiled as pure OV.** It is an attention-*weighted* mean of
   per-token effects — linear, so undistorted, but its weights are `a_t`, and reweighting *within*
   the answer span is still QK. It rises 5–15% against 2–3% for the unweighted per-token effect, and
   the difference between those two is exactly the within-span attention shift. Refiled as mixed.

3. **The first control-head set was wrong.** "Least causal" selected the three heads with
   significantly *negative* stage deltas — anti-causal heads, not null ones — and they produced a
   large significant effect in the wrong direction, which would have read as a failed control.
   Replaced with genuine nulls (|stage delta| ≤ 0.0006, per-checkpoint effect ≈ 0), which move
   nothing. The anti-causal set is retained as a separate labelled arm because the sign of its
   effect follows the sign of its own delta, which is a useful check.

4. **The `qk_shuffled` control never ran** — it required a same-length donor prompt from another
   question, and prompt lengths differ. Replaced with position-permutation of the donor pattern,
   which keeps the control on every question. It turned out not to be a null control but a
   targeting-destruction arm, and is reported as such rather than as the control it was meant to be.

5. **`.head` attribute shadowing, third occurrence.** `df.head == h` is the bound method compared to
   an int — a scalar `False` — so the mask selects nothing, silently. Fixed here and in scripts/17,
   and `tests/test_no_dataframe_attr_shadowing.py` now fails the suite on any attribute access to a
   column whose name is a `pd.DataFrame` attribute, checked per file against that file's own column
   labels so legitimate numpy uses like `arr.size == 0` are not flagged.

## 8. What is not claimed

- **That the four heads are the mechanism.** They carry ~22% of the contextual effect (EXP-016).
  This experiment explains what changed *about them*, not the remaining ~78%.
- **That "upstream" has been localised.** §3 shows the change is in their inputs. It does not say
  which earlier component produces it. That is the next experiment.
- **Anything about DPO or RLVR**, other token positions, or heads outside layers 13–15.
- The OV-swap arm transfers activations across checkpoints and is corroboration only; the QK
  conclusion does not rest on it.

## 9. Reproduce

```bash
python scripts/21_qk_ov_hybrid.py --n 100          # sections 2, the hybrids
python scripts/22_ov_write_analysis.py --n 100     # section 4, what the heads write
python scripts/23_answer_write_ablation.py --n 100 # section 5, the targeted ablation
python scripts/24_qk_weight_vs_input.py --n 100    # section 3, weights vs inputs
python scripts/25_plot_qk_ov.py
```

Questions: the frozen `results/samples/EXP-014_questions.csv` set. Seeds: pattern permutation
1000+i, random span 11, bootstrap 42 (4000 draws).
