# 002 — Which subspace-similarity metric is the headline

**Date:** 2026-08-23   **Status:** accepted

## Decision
The headline metric is **normalized projection overlap**,
`‖P_A P_B‖_F² / min(k, m) = mean cos²θ ∈ [0, 1]`, always reported alongside
`random_overlap_baseline = max(k, m) / d_model`. Principal angles, chordal distance and Grassmann
distance are computed and stored in the same row, but the narrative metric is the overlap.
Implemented in `src/subspace_geometry.overlap_report`.

## Context
Phases 1 and 2 both reduce to "are these two subspaces the same object?" — across splits, datasets,
models, and training stages. That comparison needs one number that a reader can hold, plus enough
detail to check it.

## Alternatives considered

| Metric | Why not the headline |
|---|---|
| **First principal angle θ₁** | Only reports the best-aligned direction. Two subspaces sharing one direction and orthogonal in the rest score as "aligned". Stored, not headlined. |
| **Max principal angle θ_p** | The opposite failure: dominated by the worst-estimated direction, which for a bootstrap-SVD basis is the noisiest one. Stored. |
| **Grassmann distance √(Σθ²)** | A proper geodesic metric, but unbounded above and not comparable across ranks — a rank-8 comparison accumulates more angles than a rank-2 one. Stored. |
| **Chordal distance √(Σsin²θ)** | Same rank-comparability problem. Stored. |
| **CKA / Procrustes on raw activations** | Compares representations, not the subspaces we intervene on. Wrong object. |
| **Cosine between the top singular vectors** | Only defined for rank 1, and sign-ambiguous. |

## Why chosen
- **Bounded in [0, 1]** with an interpretable reading: the fraction of the smaller subspace's energy
  lying inside the larger.
- **It is the quantity the intervention actually uses.** Ablation removes `(h Vᵀ)V`; how much of
  subspace B that removes is exactly `‖P_A P_B‖_F²`. The similarity metric and the causal edit are
  the same algebra, so a geometry result translates directly into an intervention prediction.
- **Symmetric** and invariant to the choice of basis within each subspace — which matters because
  the SVD basis is only defined up to rotation within degenerate singular values.
- **min-normalization** keeps it comparable when the two ranks differ (e.g. base rank 2 vs SFT
  rank 4).

## The baseline is not optional
Two independent uniformly-random subspaces already overlap by `max(k,m)/d_model` in expectation. In
a 2048-dim OLMo that is 0.001 at rank 2 — negligible — but the same 0.10 overlap means very
different things at rank 2 in 2048 dims and at rank 8 in 128 dims. `overlap_report` therefore
returns `random_overlap_baseline` and `overlap_over_baseline` in every row, and no overlap number is
to be quoted without them. This is why `random_overlap_baseline` is unit-tested against simulation.

## Update 2026-08-24 — the analytic baseline is not sufficient (EXP-001)

EXP-001 measured an **empirical** floor by building subspaces from disjoint halves with *shuffled*
labels. At rank 1 that floor is 0.009, close to the analytic 0.0005. **At rank ≥ 2 it is ~0.38 —
roughly 400x the analytic value.**

The analytic baseline assumes isotropic random subspaces. Real activations are strongly
anisotropic, so two meaningless subspaces estimated from the same covariance already overlap
substantially. Judging a rank-8 overlap of 0.36 against the analytic 0.004 would call it "90x above
chance" when it is 1.1x above the real floor.

**Therefore: report the shuffled-label floor alongside every overlap.** The analytic baseline stays
in `overlap_report` as a cheap sanity check and a lower bound, but it must not be the yardstick.

## Risks
- Mean cos²θ can hide a bimodal angle distribution: one perfectly shared direction and one
  orthogonal direction averages to 0.5, the same as two directions at 45°. **Mitigation:** the full
  angle vector is available and `first_/max_/mean_principal_angle_deg` are in every row. When
  overlap lands near 0.5, report the angles, not just the mean.
- Overlap says nothing about *magnitude*. Two stages can share geometry exactly while the behavior's
  strength along it differs by an order of magnitude — which is precisely the H1 prediction. Phase 2
  therefore reports overlap **and** projection magnitude, never overlap alone.

## What would make us revisit
- Overlap values clustering near the baseline everywhere → the estimator is too noisy at this N and
  the question becomes one of estimation, not geometry.
- A comparison of subspaces with very different ranks becoming central → consider reporting both
  min- and max-normalized variants.
