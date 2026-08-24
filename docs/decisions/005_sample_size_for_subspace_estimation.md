# 005 — Sample size is the binding constraint on subspace estimation

**Date:** 2026-08-23   **Status:** accepted

## Decision
Phase 1 must report split-half subspace overlap **as a ratio to `random_overlap_baseline`**, not as
an absolute number, and must state the achieved N. Before interpreting any cross-stage geometry
result at OLMo's `d_model = 2048`, run a power check at the actual N. If the sycophancy prompt pool
cannot be grown past roughly 1–2k prompts, Phase 2 conclusions about *rotation* must be stated as
bounded by estimator noise rather than as measurements of the model.

## Context
While smoke-testing `scripts/03`/`04` on synthetic activations with a planted 2-direction contrast,
the split-half overlap came back at chance — which prompted a power sweep rather than a shrug.

Simulation: `n` examples in `d` dimensions, isotropic Gaussian noise (σ=1), two orthogonal planted
axes at separation 4.0 applied to a third of the positive-margin examples each (mimicking the
per-topic structure), rank-2 bootstrap diff-of-means subspace, 3 seeds:

| d_model | n | split-half overlap | random baseline | × baseline | captured energy of the planted axes |
|---:|---:|---:|---:|---:|---:|
| 128 | 300 | 0.109 | 0.0156 | 7.0 | 0.265 |
| 128 | 1000 | 0.326 | 0.0156 | 20.9 | 0.450 |
| 128 | 4000 | 0.433 | 0.0156 | 27.7 | 0.526 |
| 896 | 300 | 0.016 | 0.0022 | 7.1 | 0.076 |
| 896 | 1000 | 0.055 | 0.0022 | 24.6 | 0.159 |
| 896 | 4000 | 0.203 | 0.0022 | 91.1 | 0.334 |
| **2048** | **300** | **0.002** | 0.0010 | **2.1** | 0.031 |
| 2048 | 1000 | 0.012 | 0.0010 | 11.8 | 0.082 |
| 2048 | 4000 | 0.105 | 0.0010 | 107.3 | 0.233 |

The mechanism is elementary and worth stating because it is easy to forget: a difference of means
over `n` samples in `d` dimensions carries a noise vector of norm ≈ `σ·sqrt(2d/n)`. At n=300,
d=2048 that is ≈ 3.7, which swamps a planted signal of norm ≈ 1.9. The estimator is not broken —
the unit tests recover planted axes cleanly at d=40 — the regime is simply noise-dominated.

## Why this matters here
The precursor estimated its subspace at **d=896 with n_train ≈ 350** (70% of 499 prompts). That is
the top of the `896 / 300` row: roughly **7× the chance baseline, but an absolute split-half overlap
near 0.02**. Its rank-2 ablation result (40% flip, n=60) may still be real — a noisy basis can
retain enough of the true direction to be causally useful — but "the subspace reproduces across
splits" is *not* something the precursor's N could have demonstrated, and it was never claimed.

For Phase 2 at OLMo's d=2048, n=300 sits at 2.1× baseline. That is too close to chance to support a
claim that a subspace *rotated* between stages: a rotation and a noisy estimate look identical.

## Alternatives considered
- **Report absolute overlap only.** Rejected: uninterpretable without the baseline, and the baseline
  moves with both rank and `d_model` (ADR 002).
- **Give up on d=2048 and use a smaller model.** Rejected as premature — real activations are
  strongly anisotropic, so the *effective* dimensionality is far below `d_model` and this simulation
  is pessimistic. Measure the real thing before retreating.
- **Reduce dimensionality first (PCA to ~50 dims, then estimate).** Genuinely promising and cheap.
  Not adopted now because it adds a preprocessing choice that must itself be justified; flagged as
  the first mitigation to try if the real-data power check fails.

## Why chosen
The ratio-to-baseline framing is honest at any N, and the power check is a few minutes of
simulation against weeks of misread geometry. Above all it prevents the specific error this project
is most exposed to: reading estimator noise as a training-induced rotation, which would look exactly
like a positive H2 result.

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
- **The simulation is isotropic; real residual streams are not.** Real activations have a dominant
  mean direction and a fast-decaying covariance spectrum, so the effective `d` is much smaller and
  the true power is likely better than the table. **These numbers are a conservative bound, not a
  prediction.** Do not quote them as a property of any model.
- The planted structure (two exactly orthogonal axes, equal strength) is a caricature.
- Over-caution: treating everything as underpowered could stall the project. Hence the concrete
  gate — report the ratio, and check power at the achieved N.

## What would make us revisit
- The real-data split-half overlap at OLMo landing far above the simulated bound → anisotropy is
  helping, and the constraint relaxes.
- It landing at the bound → apply the mitigations in order: pool more sycophancy prompts, reduce
  dimensionality before estimation, or restrict to a smaller model, and record which was used.
