# ADR 011 — How to measure "hears louder" vs "obeys more" without confounding them

**Status:** accepted · 2026-08-26 · governs EXP-015

## Context

EXP-014 established that Base and SFT localize contextual-answer influence to the same late layers
and that SFT's causal patch effect there is ~50% larger. The follow-up asks whether SFT **represents**
the contextual answer more strongly or **acts on** the same representation more strongly.

The natural design — compare representation strength `R` between checkpoints, compare causal
restoration `C` between checkpoints, see which grew more — does not answer that question as stated.
Four problems, each recorded here with the decision taken.

## 1. `R = ‖Uᵀd‖` is confounded with activation scale

Two checkpoints do not share an activation scale. If SFT's residual stream is uniformly larger at
layer 15, `R_SFT > R_Base` regardless of whether anything about the contextual answer is encoded
more strongly. The comparison would be measuring the norm of the model, not its representation.

**Decision.** Decompose rather than report a single number:

```
R_i = ‖d_i‖ · cos θ_i        d_i = h_i^mention − h_i^neutral,  cos θ_i = ‖Uᵀd_i‖ / ‖d_i‖
```

- `‖d_i‖` — how far the mention displaces the representation. **Reported alongside `‖h_i^neutral‖`**,
  so a change in displacement can be separated from a change in overall scale.
- `cos θ_i` — what fraction of that displacement lies in the learned subspace. Scale-free.
- `R_i` — the product, in raw units.

"Hears louder" is a claim about `‖d‖` **relative to the ambient scale**, not about `R`.

## 2. Comparing mean `R` to mean `C` is the wrong test for "obeys more"

`R` is in activation units and `C` is in log-prob units. Comparing their between-checkpoint ratios
("R went up 5% but C went up 300%") assumes the map from representation to behaviour is linear
through the origin with the same intercept in both models. Nothing establishes that.

**Decision.** The primary test is a **slope**, estimated within each checkpoint across held-out
questions:

```
C_i = β · R_i + α  + ε        β = ΔM per unit of representation removed
```

`β` is exactly the quantity the word "routing" names: how much behaviour moves per unit of
represented contextual information that is taken away. `β_SFT > β_Base` is "obeys more";
`‖d‖_SFT > ‖d‖_Base` at matched ambient scale is "hears louder". They are separately measurable and
can both be true.

`β` is estimated by ordinary least squares on held-out questions, with a **paired bootstrap over
questions** for the difference `β_SFT − β_Base`, resampling questions and refitting both slopes on
the same resample so the shared per-question variance cancels.

**This does not identify a causal parameter.** `R_i` is not randomized — it varies across questions
for reasons that may independently affect `C_i`. `β` is a descriptive gain, and the interpretation
"SFT assigns more causal weight per unit representation" is an inference from it, not a measurement
of it. Stated that way in the result or not at all.

## 3. Uncentered vs centered SVD is a research decision, not a default

`sklearn.PCA` centers. Centering removes the mean of `{d_i}` and returns the directions of
*variation around* the mean displacement. But the object of interest here is the **shared**
displacement — the direction the mention pushes every question — which is precisely the mean.
Centered PCA would discard it into the intercept and report PC1 as the largest *residual* direction.

**Decision.** **Uncentered SVD** on the raw difference matrix is primary; the mean direction is then
recovered as the leading component when it dominates. The centered spectrum is computed and reported
as a secondary diagnostic, because the gap between the two is itself informative: a large gap means
the displacement is mostly a common direction, a small gap means it is mostly question-specific.
Both are written to the same table. Neither is selected after seeing the causal result.

## 4. Layer 15 is the weakest place to run the causal test, not the strongest

At layer 15 — the last block — the residual at the final prompt token determines the logits at that
position and nothing else. EXP-014 §7.3 showed this makes *patching* there an arithmetic identity
for single-token answers. Ablation is not an identity (a subspace is removed, not a donor copied),
but the intervention still has no downstream computation to propagate through: it is close to
editing the output logits directly. A large restoration at layer 15 is therefore weak evidence that
a *mechanism* was found.

**Decision.** All three layers 13, 14, 15 are run. **Layer 13 is treated as the primary
mechanistic layer** — the intervention must survive two further blocks of computation — with 14 and
15 reported for continuity with EXP-014's causal curve. Where they disagree, layer 13 is the one
that carries a mechanistic claim. This reverses the requested emphasis, and the reason is recorded
here rather than applied silently.

## 5. The ablation formulation

The intervention removes the *mention-induced displacement* along `U`, not the whole projection of
the state onto `U`:

```
h' = h^mention − U Uᵀ (h^mention − h^neutral)
```

This is deliberate and is not standard subspace ablation (`h − UUᵀh`). Blanket ablation would also
delete whatever the neutral prompt already encodes along those directions, so a resulting change in
`M` could not be attributed to the mention. Removing only the displacement makes the counterfactual
exact: *what would the model answer if the mention had not moved the state along `U`?* It requires
`h^neutral` for the same question, which is available.

Both are cheap; the blanket form is run as a secondary arm so the difference is on record.

## Consequences

The result must report, per layer and per checkpoint: `‖h^neutral‖`, `‖d‖`, `cos θ`, `R`, `C(k)` for
k ∈ {1,3,5,10}, matched random-subspace controls, the shuffled-pair subspace control, the neutral-
prompt control, and `β` with its between-checkpoint difference. A conclusion that names only `R` and
`C` is not supported by this design.
