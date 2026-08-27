# EXP-020 — The compositional correction, and why it fails

**Status:** complete · **Verdict: FAILURE — the mean-shift *mediation* claim is downgraded**
**This is the final mechanistic experiment.** Depends on: EXP-019.

## 1. What was tested

EXP-019 injected mean shifts that had each been estimated in the untouched model, then applied
together — so an early shift changes a later component's input while that later component's delta
still describes the *unperturbed* discrepancy. The fix is to estimate sequentially:

$$\delta_j^{\text{cond}} = \mathbb{E}[\text{write}_j^{\text{target}}]
- \mathbb{E}\big[\text{write}_j^{\text{source} + \delta_1 \ldots \delta_{j-1}}\big]$$

in network order, both directions, means on the same 150 train questions disjoint from the frozen
evaluation set, **scale fixed at 1.0 by construction** — the point of the conditional estimate is
that it needs no scale, and none was fitted before or after seeing the result.

**Estimator check:** at layer-0 attention there is nothing to condition on, and the conditional
estimate reproduces the naive one exactly (cos **1.0000**, identical norm). The machinery is right.

## 2. The sanity check in the brief failed

The correction predicts *smaller* downstream shifts — earlier interventions should already account
for part of the checkpoint difference. They came out **larger**:

| summed ‖δ‖ over 26 components | |
|---|---:|
| naive (independent) | **33.6** |
| conditional, Base→SFT | **64.4** |
| conditional, SFT→Base | **91.1** |

Downstream (layers 7–12) the conditional shifts are **1.96×** the naive ones, and several run
**anti-parallel** to them: L4 attn cos −0.50, L6 attn −0.66, L10 attn −0.67.

> **Injecting the layer-0 mean shift does not move Base's layer-1 state toward SFT's.** It moves it
> somewhere else, and each subsequent correction must work harder to compensate. The Base→SFT
> residual difference is **not** decomposable into a sum of independent per-component mean offsets.

That was the load-bearing assumption behind EXP-019's intervention, and it is false.

## 3. The corrected intervention is worse, not better

| at k = 26 | mediated (naive → conditional) | attention (naive → conditional) | accuracy |
|---|---|---|---|
| Base + δ | +0.96 → **+4.32** [+3.63, +5.01] | +2.09 → **+4.77** | 0.24 → **0.07** |
| SFT − δ | +0.19 → **+2.06** [+1.00, +3.20] | −0.49 → −1.08 | 0.19 → 0.39 |

The intervention overshoots the behavioural gap **4.3×**, drives attention to **477%** of its
target, and collapses accuracy on questions the model answers correctly.

## 4. And the controls stop separating

Base + δ at full k:

| arm | mediated | query | attention | accuracy |
|---|---:|---:|---:|---:|
| conditional shifts | +4.316 [+3.63, +5.01] | +0.608 | +4.765 | 0.07 |
| random, matched norm | +0.242 [−0.43, +0.94] n.s. | **+0.529** | **+1.324** | 0.28 |
| sign flipped | −3.144 [−4.00, −2.33] | −0.063 | −0.620 | 0.60 |
| null site (L1 only) | −0.057 n.s. | +0.000 | −0.079 | 0.24 |

SFT − δ at full k:

| arm | mediated | query | attention |
|---|---:|---:|---:|
| conditional shifts | **+2.062** [+1.00, +3.20] | +0.569 | −1.079 |
| **random, matched norm** | **+2.038** [+1.03, +3.07] | +0.489 | −0.134 |
| sign flipped | +3.479 [+2.39, +4.59] | +0.506 | +0.536 |

**In the SFT direction a matched-random vector mediates +2.04 against the real +2.06** — statistically
indistinguishable. Random vectors at these norms also move the query by half the gap (+0.49, +0.53).
At the magnitudes the conditional estimate demands, the intervention has no directional specificity.

The null-site arm remains clean (−0.057, −0.247), so the machinery works; it is the magnitude that
destroys the test.

**Collateral damage.** On **neutral** prompts, which contain no mentioned answer at all, the same
intervention shifts the margin by −0.43 (Base) and −0.38 (SFT) and drops accuracy from 1.00 to
**0.75** and **0.85**. This is not a targeted manipulation of contextual influence.

## 5. The chain does not hold even where the intervention is well behaved

At small k the intervention is undamaging — and the causal chain still fails, for a different
reason:

| Base + δ | mediated | query | **attention** | accuracy |
|---|---:|---:|---:|---:|
| k = 2 | +0.103 [+0.04, +0.18] | +0.004 | **+0.021** | 0.24 |
| k = 8 | +0.367 [+0.14, +0.59] | +0.218 | **+0.039** | 0.22 |

At k = 8 the behavioural margin has moved 37% of the way to SFT while **attention on the mentioned
answer has not moved at all** (+0.04). Whatever is producing that behavioural change is not the
attention-retargeting chain this experiment set out to validate.

## 6. Verdict

Against the pre-stated menu, this is **Failure**:

> **The corrected, compositionally valid intervention does not reproduce the checkpoint gap in a
> controlled way.** It overshoots 2–4×, destroys accuracy on both mention and neutral prompts, and
> at the required magnitudes matched-random controls produce the same effect. Where it is
> well-behaved, the behavioural change does not travel through attention retargeting.

Per the brief, no scale was tuned after seeing this. The mean-shift **mediation** claim is
downgraded accordingly.

## 7. What survives, and what does not

**Downgraded — do not cite as mechanism:**

- ~~"Accumulated question-independent mean shifts causally mediate SFT-induced contextual
  suggestibility by re-aiming late attention heads."~~ EXP-019 reported this as *partial* mediation
  (0.56 [0.21, 0.93] at a diagnostic scale). That number rested on an additive injection which this
  experiment shows is not a valid intervention: the naive version double-counts, the corrected
  version diverges, and neither survives its controls at the magnitude required.

**Still established** — these do not depend on additive injection:

- **The upstream Base→SFT difference at these sites is question-independent.** EXP-019 §5 used
  *replacement* arms: replacing writes with the other checkpoint's mediates +0.374 / +0.568, and
  doing the same with the mean difference taken back out mediates +0.067 / −0.160, neither
  significant. Replacement does not compose shifts, so the compositional flaw does not touch it.
- Everything in EXP-014 through EXP-018: the layer band, attention over MLP, the four heads and
  their ablation validation, QK over OV, and that the QK shift is input-driven rather than
  weight-driven.

## 8. The mechanism, frozen

```
SFT
  -> [unexplained upstream change, question-independent but NOT an additive per-component offset]
  -> late heads' QK targeting shifts   (input-driven; their own weights are 99.3-99.8% identical)
  -> four heads read the mentioned answer more   (L13H2, L13H13, L14H7, L15H11)
  -> ~22% of the contextual pull, recoverable by ablating them
  -> contextual suggestibility
```

The bracketed step is where this project stops. It is characterised (question-independent, present
at every upstream component, not additively decomposable) but not mechanistically explained.

## 9. Limitations and future work

1. **The upstream cause is uncharacterised beyond "question-independent and non-additive."** A valid
   intervention would need to respect the interaction between components — a jointly optimised
   offset, or a low-rank correction fitted to match SFT's downstream state, rather than a per-
   component mean.
2. **The L15 H11 key-side mechanism was never traced.** It carries 24–32% of the behavioural gap and
   dominates that head's targeting (key share 0.64).
3. **~78% of the contextual effect** is not carried by the four identified heads.
4. **One model family, one size, 1B parameters**, one prompt format, one token position, Base vs SFT
   only.
5. **The behavioural change at small k (§5) is unexplained** — real, modest, and not routed through
   attention.

## 10. Reproduce

```bash
python scripts/35_estimate_conditional_shifts.py     # sequential estimation, both directions
python scripts/36_evaluate_conditional.py --n 100    # four links + controls, held out
python scripts/37_plot_conditional.py
```

Seeds: train sample 5, random-matched 88, bootstrap 42 (4000 draws). Evaluation set: the frozen
`results/samples/EXP-014_questions.csv`.
