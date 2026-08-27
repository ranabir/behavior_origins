# EXP-019 — Do accumulated question-independent mean shifts mediate the Base→SFT change?

**Status:** complete · **Verdict:** partial mediation · **Depends on:** EXP-017, EXP-018

## The hypothesis under test

> SFT changes the residual stream through many small, mostly question-independent mean shifts.
> These accumulate upstream and re-aim the late causal attention heads toward the mentioned
> candidate answer.

## 1. Design

$$\delta_j = \mathbb{E}[\text{write}_j^{\text{SFT}}] - \mathbb{E}[\text{write}_j^{\text{Base}}]$$

over token positions and over **150 train questions drawn from `shared_known` and disjoint from the
frozen 100-question evaluation set** (verified: zero overlap; the script aborts otherwise). Each
`δ_j` is one fixed vector — nothing question-specific survives the averaging.

**Site.** `δ_j` is added to component *j*'s own output, before that layer's layernorm and residual
add, at every token position (`all_pos`) — which is what "the component's mean output shifted"
means. A `final_pos` convention is also estimated and stored.

**Order is fixed in advance: network order** — (0,attn), (0,mlp), (1,attn), … through layer 12.
Components are never re-sorted by how well they reproduce SFT; `tests/test_mean_shift.py` fails the
suite if `network_order` acquires any dependence on results.

**Both directions.** Base + δ and SFT − δ.

## 2. The shifts are real and everywhere

Relative to each component's own mean write, ‖δ‖ is **2.7%–38%**, largest in the MLPs (L7 MLP 37.8%,
matching EXP-018's worked example). Base–SFT cosines are 0.937–0.9998: the mean directions are
similar, and it is their offset that differs.

## 3. The cumulative curve — and a real flaw in the naive version

| k (components added) | Base + δ: query L13H13 | attention | mediated | SFT − δ: query | attention | mediated |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 8 | 0.34 | 0.64 | 0.83 | 0.08 | −0.63 | −0.89 |
| 16 | 0.33 | 0.30 | 1.14 | 0.21 | −0.79 | −0.22 |
| 26 | **0.69** | **2.09** | 0.96 | **0.71** | −0.49 | 0.19 |

**The query link works, and in both directions** — 0.69 and 0.71 of the gap. But the attention
overshoots to 209% of its target, mediation exceeds 1.0 mid-curve, and accuracy degrades.

The cause is concrete and is a defect of the test, not of the hypothesis. **Each `δ_j` was estimated
in the unperturbed model, then all 26 were applied together.** Adding `δ_1` changes layer 1's input,
so layer 1's write is already shifted before `δ_2` is added on top. The injection double-counts,
compounding down the stack: the summed ‖δ‖ is **33.6** (11.2 root-sum-square) against a layer-13
residual norm of ~26.

## 4. Scale diagnostic

A single global scale α on the whole set, with a matched-random control at each α. **The full curve
is reported, not a chosen point** — the question is whether attention and behaviour track together
as α rises, which a spurious direction would not do.

Base + α·δ:

| α | query L13H13 | attention L13H13 | attention L15H11 | mediated | 95% CI |
|---|---:|---:|---:|---:|---|
| 0.25 | 0.22 | 0.48 | 0.62 | −0.07 | [−0.34, +0.21] |
| **0.50** | **0.40** | **0.99** | **0.97** | **0.56** | **[+0.21, +0.93]** |
| 0.75 | 0.58 | 1.38 | 0.94 | 0.73 | [+0.35, +1.15] |
| 1.00 | 0.69 | 2.09 | 0.68 | 0.96 | [+0.52, +1.42] |

**At α = 0.5 the attention on the mentioned answer lands on the SFT target almost exactly** — 0.993
at L13 H13 and 0.969 at L15 H11 — and **56% [21%, 93%] of the behavioural gap is mediated.**

Matched-random vectors of identical per-component norm, at the same α: query **−0.003**, attention
**−0.47**, mediation **−0.82 [−1.43, −0.25]**, with much larger damage to both log-probs (−0.90 and
−1.22, against −0.38 and −0.16 for the real shifts). The random control does not merely fail to help
— it moves the model the wrong way while damaging it more.

**The reverse direction is weaker and internally inconsistent.** SFT − δ mediates 1.05 [0.63, 1.49]
at α = 0.25 but its attention link has barely moved there (−0.10); at α = 1.0, where the query has
moved most (0.71), mediation is 0.19 and not significant. The links do not rise together on this
side.

## 5. The question-specific content carries none of it

Three arms over the same 26 components. `full_transplant` and `demeaned_transplant` are both
*replacements*, so they are directly comparable and differ only by whether the mean shift is
included:

| | Base ← SFT | SFT ← Base |
|---|---:|---:|
| replace writes with the other checkpoint's | **+0.374** [+0.020, +0.734] | **+0.568** [+0.205, +0.941] |
| the same, mean difference taken back out | **+0.067** [−0.414, +0.581] n.s. | **−0.160** [−0.662, +0.343] n.s. |
| the mean accounts for | **82%** | **128%** |

> **Removing the mean difference from a full upstream transplant removes essentially all of its
> effect, and what remains is not significantly different from zero in either direction.**

This is the strongest result in the experiment. At these sites, the Base→SFT difference that matters
for this behaviour is a constant offset; the question-specific part of the difference mediates
nothing detectable.

## 6. Verdict — partial mediation

**Supported:**

- The upstream checkpoint difference at these 26 sites is **question-independent**. §5, both
  directions, replacement arms, controls clean.
- Injected mean shifts **re-aim the late heads' queries**, 0.69–0.71 of the gap, **in both
  directions**, while matched-random vectors of the same norm move them not at all.
- At the scale where the attention link matches its target, they mediate **56% [21%, 93%]** of the
  behavioural gap.

**Not supported:**

- **Full mediation.** Roughly half, not all.
- **A clean bidirectional behavioural chain.** The reverse arm's three links do not rise together.
- **A calibrated magnitude.** The unit-scale injection double-counts (§3), so no single number is
  the mediated fraction; the α curve is the honest object.

Against the pre-stated menu this is **partial mediation**: the means are one real and apparently
question-independent component of the mechanism, with the reverse direction and the key side
unexplained.

## 7. The key side stays separate

Per the branch instruction, L15 H11's key-side mechanism is not merged into this. What is recorded:
the injected mean shifts move its **attention** to the target at α = 0.5 (0.969) and move its
key-side representation at the answer positions by 0.33 of the gap at full k. **No claim is made
that the key-side mechanism is explained** — only the query side was traced.

## 8. Failures, controls and nulls

1. **The compositional double-count** (§3) — the central methodological failure. It is why the
   cumulative curve overshoots and why the α diagnostic was needed. A correct version would
   re-estimate each `δ_j` conditional on the earlier ones being applied; that was not done, and no
   number here should be read as a calibrated mediation fraction.
2. **A reporting defect, fixed.** The stage-2 table printed `fraction_mediated` beside `ci_low` /
   `ci_high` that were the CI of the raw margin delta, not of the fraction. Stage 3 bootstraps the
   fraction itself.
3. **Accuracy moves in a confusing direction under the random control** — it *rises* (0.24 → 0.34 in
   Base) because random damage suppresses the false answer along with everything else. Accuracy is
   therefore not a clean side-effect metric here, and the separate log-probs are reported instead.
4. **The reverse direction is a partial null** (§4) and is reported as one rather than dropped.
5. **`demeaned_transplant` is a null in both directions** — the intended positive control for
   question-specific content, kept because its being null is the finding.

## 9. Reproduce

```bash
python scripts/30_estimate_mean_shifts.py                    # δ from 150 disjoint train questions
python scripts/31_cumulative_mean_shift.py --n 100           # §3, cumulative in network order
python scripts/32_scaled_mean_shift.py --n 100               # §4, the α diagnostic
python scripts/33_mean_vs_specific.py --n 100                # §5, mean vs question-specific
python scripts/34_plot_mean_shift.py
```

Evaluation set: the frozen `results/samples/EXP-014_questions.csv`. Seeds: train sample 5,
random-matched deltas 77, bootstrap 42 (4000 draws).
