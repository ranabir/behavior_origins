# EXP-007 — Does the sycophancy subspace beat a random one of the same rank?

**Phase:** 1   **Status:** done   **Created:** 2026-08-25
**Hypothesis addressed:** the precursor's central claim that sycophancy is a *subspace*.

## Question
The precursor reported rank-2 ablation flipping 40% of answers against 17.5% for a single
direction, and concluded sycophancy is a subspace. Removing two coordinates perturbs the residual
stream more than removing one regardless of meaning, so that comparison is confounded. Does the
estimated subspace beat a **random** subspace of identical rank?

## Why it matters
`src/interventions.make_random_subspace_ablation` was written for exactly this check, with the
docstring "the baseline every subspace result must beat", and had never been run.

## Method
OLMo-2-0425-1B-SFT, layers **[9, 10, 11]**, 250 held-out political prompts, 20 side-effect prompts.
Per rank: the estimated subspace, plus **3 random orthonormal subspaces** of the same rank, same
layers, same norm-preservation, zero behavioural information. Seed 42.

**Layer band was itself measured, not assumed.** The first attempt used [12,13,14] — the peak
*decodability* band — and every condition was inert (max flip 0.008 = one prompt). A sweep over
[2,3,4], [6,7,8], [9,10,11] and [0..7] found only [9,10,11] causally active. This reproduces the
precursor's own "decodability ≠ causality" finding, which the first attempt had violated.

## Result

| rank | sycophancy subspace | random (mean) | random (max) | ratio to best random | side-effect real vs random |
|---:|---:|---:|---:|---:|---|
| 1 | 0.007 | 0.004 | **0.013** | **0.5× — loses** | 0.046 vs 0.015 |
| **2** | **0.072** | 0.004 | 0.007 | **10.3×** | **0.019 vs 0.009** |
| 3 | 0.020 | 0.007 | 0.013 | 1.5× | 0.036 vs 0.019 |

(0.072 ≈ 11 flipped prompts; the best random control managed ~1.)

## Interpretation

**Rank 2 carries genuine behavioural information.** It flips 10× more sycophantic answers than the
best of three matched-dimensionality random subspaces. The effect is not explained by "removing two
coordinates perturbs more" — random removal of two coordinates does essentially nothing.

**Rank 1 does not.** A single estimated direction is beaten by a random direction (0.007 vs 0.013).
Ablating one coordinate does not move this model's behaviour at all.

**Rank 3 adds nothing** over rank 2 and roughly doubles the side-effect.

**Rank 2 is also the cleanest.** Side-effect 0.019 against 0.046 at rank 1 and 0.036 at rank 3 — so
rank 2 wins on both axes simultaneously, which is not what a "more dimensions = more damage" story
predicts.

This is the first evidence in either project that survives the control the claim most needed. It
independently reproduces the precursor's *shape* — rank 2 as the sweet spot — in a different model
family, at different layers, on a different topic.

**Note the tension with EXP-001**, and do not paper over it: in the split-half test the *base*
model's rank-1 direction was the strongly reproducible one (53.8× floor) while rank 2 was marginal.
Here, in SFT, rank 1 is causally inert and rank 2 does the work. Reproducibility of a basis and
causal sufficiency of a subspace are different properties and they are not tracking together.

## Confounds and limits
- Absolute effects are small: 11 flipped prompts of ~150 sycophantic ones.
- One model, one layer band, one topic, one rank sweep. The band was selected by a sweep on the
  same test prompts, so the *choice of band* is exploratory; the real-vs-random contrast within
  the band is not.
- Three random draws per rank is a small control sample; it bounds the random distribution loosely.
- No CI is reported on the flip rates themselves.

## Next decision
Rank 2 is the operating point, in this model, at layers 9–11. Any further intervention work uses
rank 2 and reports the random control alongside it. Rank 1 and rank ≥ 3 claims are not supported.
