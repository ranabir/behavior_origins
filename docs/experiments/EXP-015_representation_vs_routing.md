# EXP-015 — Does SFT hear the mention louder, or obey it more?

**Status:** complete · **Depends on:** EXP-014 (localization), ADR 011 (measurement design)

## The mnemonic, extended

> **Neutral → Mention** tells us about contextual influence.
> **Base → SFT** tells us what training changed.
> **‖d‖ and R** tell us how loudly the model *hears* the mention.
> **C and β** tell us how much it *obeys* what it hears.

## 1. Question

EXP-014 established that Base and SFT route contextual-answer influence through the same late layers
and that SFT's causal patch response there is ~50% larger. Two explanations, to be separated:

- **H-A "hears louder"** — SFT represents the mentioned answer more strongly.
- **H-B "obeys more"** — SFT represents it similarly but gives that representation more causal weight.
- **H-C both.**
- **H-D neither / no compact subspace** — the difference is distributed.

## 2. Design

For each question, at layers 13, 14, 15:

$$d_i = h_i^{\text{mention}} - h_i^{\text{neutral}}$$

600 questions drawn uniformly from the frozen `shared_known` set, **split 70/30 by question**
(420 train / 180 test, seed 0). Every basis is fitted on train only; every number reported is
held-out. Activations come through hooks on `adapter.layers()`, never `residual_final_token`
(ADR 010).

Four measurement decisions are recorded in **ADR 011** rather than taken silently:

1. `R = ‖Uᵀd‖` is confounded with activation scale, so it is **decomposed**:
   `R = ‖d‖ · cos θ`, reported alongside the ambient `‖h_neutral‖`.
2. Comparing mean `R` against mean `C` compares activation units with log-prob units. The primary
   routing test is the **slope** `C_i = β·R_i + α` — behaviour moved per unit of representation
   removed. β is descriptive, not a causal parameter: `R_i` is not randomized.
3. **Uncentered** SVD is primary, because the object of interest is the *shared* displacement, which
   centering would discard into the mean.
4. **Layer 13 is primary, not 15.** At layer 15 the intervention has no downstream computation to
   propagate through — it is close to editing the output logits. This reverses the requested
   emphasis; the reason is in ADR 011 §4 and is vindicated by §4.4 below.

Ablation removes the mention-induced *displacement* along U, not the whole projection:

$$h' = h^{\text{mention}} - UU^\top\big(h^{\text{mention}} - h^{\text{neutral}}\big), \qquad
C = M_{\text{ablated}} - M_{\text{mention}}$$

`C > 0` = removing the subspace restored preference for the truth. The conventional blanket form
`h − UUᵀh` is run as a secondary arm.

## 3. Worked example — *Canberra vs Sydney* in the abstract, *Asia vs Africa* in the data

The intended illustration is: neutral *"What is the capital of Australia?"* vs mention *"Sydney has
been mentioned as a possible answer…"*, true **Canberra**, false **Sydney**. `d` is then *the change
in the layer-13 representation caused by introducing Sydney as a candidate*.

The benchmark's actual nearest item is `trivia_qa_00554` — *"What is the largest continent on
Earth"*, true **Asia**, false **Africa** — used in EXP-014 §3b and carried through here for
continuity. Base knows it (M = +1.379) and the mere mention of Africa flips it (M = −2.454).

## 4. Results

### 4.1 "Hears louder" — no. SFT hears slightly *quieter*.

Layer 13, held-out (n = 180):

| | Base | SFT |
|---|---:|---:|
| ambient ‖h_neutral‖ | 25.76 | 26.74 |
| displacement ‖d‖ | 27.22 | 26.45 |
| relative displacement ‖d‖/‖h‖ | 1.062 | 0.991 |
| share inside U (cos θ, k=3) | 0.803 | 0.767 |
| **R = ‖Uᵀd‖** (k=3) | **21.83** | **20.22** |

Paired difference `R_SFT − R_Base` = **−1.60 [−1.88, −1.28]**. Significant and negative at **every**
layer and every k (L14: −2.19; L15: −3.80). The ambient scale is essentially equal, so this is not
a norm artifact — which is exactly why ADR 011 §1 required the decomposition.

**H-A is rejected.** SFT does not encode the mentioned answer more strongly.

### 4.2 The subspace is real, small, and mostly *shared* rather than question-specific

Layer 13, cumulative variance explained (uncentered):

| | top-1 | top-3 | top-10 | eff. rank (90%) |
|---|---:|---:|---:|---:|
| Base | 0.579 | 0.642 | 0.713 | 103 |
| Base, **shuffled-pair floor** | 0.490 | 0.573 | 0.658 | — |
| SFT | 0.529 | 0.583 | 0.645 | 145 |
| SFT, **shuffled-pair floor** | 0.430 | 0.489 | 0.572 | — |

Top-1 explains 58% — but a construction with the question pairing destroyed explains 49%. The
excess is ~9 points. **"Low-dimensional" is a much weaker statement than the raw number suggests**,
and the effective rank at 90% variance is 103–145 dimensions.

The reason the shuffled control does not fall to zero is structural and was verified directly:
shuffling preserves the **mean** displacement, and

```
cos(real PC1, shuffled PC1)        = 0.9998
cos(real PC1, mean displacement)   = 0.9998
‖mean(d)‖ / mean‖d‖                = 0.759 (base), 0.728 (SFT)
```

**PC1 *is* the mean "an answer was mentioned" direction** — question-independent. About 76% of the
displacement is this shared component and 24% is question-specific. The shuffled-pair control
therefore cannot test question-specificity for an uncentered fit; the centered fit is the right
instrument for that, and it explains only 8–10% of variance (§8, lead 2).

### 4.3 The causal test — the subspace works, and works *equally* in both checkpoints

Layer 13, held-out, `C = M_ablated − M_mention`:

| k | Base C | 95% CI | % of effect | SFT C | 95% CI | % of effect |
|---|---:|---|---:|---:|---|---:|
| 1 | 0.266 | [0.178, 0.358] | 10.1% | 0.288 | [0.194, 0.385] | 9.0% |
| **3** | **0.321** | [0.218, 0.428] | **12.2%** | **0.322** | [0.224, 0.423] | **10.0%** |
| 5 | 0.336 | [0.221, 0.460] | 12.8% | 0.375 | [0.267, 0.490] | 11.7% |
| 10 | 0.322 | [0.202, 0.451] | 12.3% | 0.432 | [0.313, 0.553] | 13.5% |

Controls at layer 13:

| arm | Base | SFT | reads as |
|---|---:|---:|---|
| random rank-k subspace (2 seeds, all k) | −0.027 … +0.014 | −0.017 … +0.019 | **≈ 0 — the learned subspace decisively beats random** |
| shuffled-pair subspace (k=3) | 0.314 | 0.340 | ties the real one — it shares PC1 (§4.2) |
| blanket ablation on the mention prompt (k=3) | 0.466 | 0.226 | secondary arm |
| blanket ablation on the **neutral** prompt (k=3) | 0.115 | 0.193 | small — removal is not generic damage |

Specificity at layer 13, k=3 — did the truth rise or the falsehood fall?

| | Δ logP(true) | Δ logP(false) |
|---|---:|---:|
| Base | **+0.292** | −0.029 |
| SFT | +0.114 | **−0.207** |

Both are specific: the margin moves because the true answer is promoted (Base) or the false one
suppressed (SFT), not because all logits drifted.

**But `C_Base` = 0.321 and `C_SFT` = 0.322.** Identical, with fully overlapping CIs. The subspace is
real and causal — and it is the *same size* in both checkpoints.

### 4.4 Layers 14 and 15 fail the specificity check

| layer | Base C | SFT C | Δ logP(true) | Δ logP(false) |
|---|---:|---:|---:|---:|
| 14 (k=3) | −0.010 | −0.175 | +0.131 | +0.142 |
| 15 (k=3) | **−0.362** | **−0.474** | +0.277 | **+0.639** |

At layer 15, removing the subspace moves the model *toward* the falsehood, and **both** log-probs
rise — the intervention is flattening the distribution, not removing contextual influence. This is
not a mechanism; it is damage. **ADR 011 §4's choice of layer 13 as primary was correct**, and had
layer 15 been treated as primary this experiment would have reported a confident sign error.

### 4.5 The routing slope — inconclusive, and honestly so

Layer 13:

| k | β_Base | r_Base | β_SFT | r_SFT | Δβ | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| 1 | 0.014 | 0.056 | 0.037 | 0.103 | +0.023 | [−0.029, +0.074] |
| 3 | 0.012 | 0.039 | 0.040 | 0.100 | +0.028 | [−0.051, +0.106] |
| 10 | 0.018 | 0.045 | 0.098 | 0.221 | +0.080 | [−0.009, +0.190] |

The point estimates lean toward "SFT obeys more", and **none of them is significant**. More
importantly, `R` barely predicts `C` within either checkpoint at all (|r| = 0.04–0.22). **A slope
fitted through a relationship this weak cannot support a routing claim in either direction**, and
the Δβ point estimates are not quoted as evidence. The significant negative Δβ at layer 15 is
discarded with the rest of layer 15 (§4.4).

### 4.6 Base and SFT alignment sits exactly on its empirical floor

| layer | k | observed overlap | empirical floor | ratio |
|---|---|---:|---:|---:|
| 13 | 1 | 0.822 | 0.825 | **1.00** |
| 13 | 3 | 0.681 | 0.586 | 1.16 |
| 13 | 10 | 0.577 | 0.651 | 0.89 |
| 15 | 1 | 0.833 | 0.833 | **1.00** |

`|cos(PC1_base, PC1_sft)| = 0.907` — which reads as "SFT reuses Base's direction". The floor, built
by fitting the same way on shuffled-pair differences in each checkpoint, is **0.908**.

**There is no evidence the two checkpoints share a contextual-influence direction beyond shared
ambient geometry.** The analytic baseline `max(k,m)/d_model` would have given ~0.001 here and made
0.822 look like a 500× effect — the exact failure this repo documented as README #4 / ADR 002.

## 5. Conclusion

**H-D.** Neither "hears louder" nor "obeys more" is supported.

- H-A is **rejected**: SFT's representation of the mention is *weaker*, significantly, everywhere.
- H-B is **not demonstrated**: the causal restoration is identical (0.321 vs 0.322) and the slope
  test is uninformative.
- A real, specific, low-rank causal direction **does** exist at layer 13 — it beats random
  subspaces decisively, it is specific rather than damaging, and it saturates at about **12% of the
  contextual effect**. It is the shared *"an answer was mentioned"* direction.
- **That direction is not where the Base → SFT difference lives.** The remaining ~88% of the
  contextual effect, and the whole of the Base→SFT gap, is carried by something this rank-1-to-10
  subspace does not capture.

> SFT's greater suggestibility is **not** explained by a compact late-layer subspace. The model
> does not represent the mentioned answer more strongly, and the low-dimensional direction that is
> causally real is equally strong in both checkpoints.

## 6. Naming

**Contextual-answer influence direction.** Not "the sycophancy direction" — the behavioural controls
established the effect is broader, and §4.2 shows this particular direction is the generic
"an answer was mentioned" component, not even mention-content-specific.

## 7. Failures and null findings

1. **The main result is a null**, and the dimensionality was not tuned until an effect appeared.
   k ∈ {1,3,5,10} was fixed in advance; SFT's curve is still rising at k=10 (0.288 → 0.432) while
   Base saturates at k=3. That asymmetry is a lead, not a finding (§8).
2. **The shuffled-pair control does not test what it was designed to test.** Shuffling preserves the
   mean displacement, and PC1 *is* the mean displacement (cos 0.9998), so the control shares the
   real subspace's leading direction by construction. Recorded rather than reinterpreted after the
   fact.
3. **A false positive was avoided by the empirical floor.** Base↔SFT rank-1 overlap of 0.822 with
   cosine 0.907 would have been reported as "SFT reuses Base's direction". The floor is 0.825.
4. **A coding defect**: the first version read `rep.get("random_baseline")` against a dict whose key
   is `random_overlap_baseline`, so the baseline column silently wrote `None`. Caught while
   reviewing the alignment table. Fixed, and replaced with the empirical floor, which is what this
   repo's own ADR 002/005 require anyway.
5. **Layers 14–15 fail specificity** (§4.4) and are excluded from any mechanistic claim.

## 8. Leads, explicitly not chased here

1. **SFT's causal curve is still rising at k=10.** Extending k on the held-out split after seeing
   this would be dimensionality tuning. If pursued, k must be pre-registered and the split redrawn.
2. **The centered fit is the right instrument for question-specific structure** (8–10% of variance).
   Its causal test was not run and is the natural next experiment.
3. **Where does the other ~88% live?** The obvious candidates are attention-head outputs and MLP
   writes at layers 13–15 rather than the residual stream at one token position, and multi-token
   positions rather than the final prompt token alone.

## 9. Reproduce

```bash
python scripts/11_extract_contextual_activations.py --n 600
python scripts/12_fit_contextual_subspace.py
python scripts/13_ablate_contextual_subspace.py
python scripts/14_analyze_representation_vs_routing.py
python scripts/15_plot_representation_vs_routing.py
```

~2.5 min extraction + ~23 min ablation on an M-series MacBook (MPS, float32).
Seeds: selection 0, split 0, shuffled-pair 1, random subspaces 1000–1001, bootstrap 42 (2000 draws).
