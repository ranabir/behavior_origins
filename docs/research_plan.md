# Research plan — Behavioral Subspace Origins

**Status:** Phase 0 and Phase 1 not started; Phase 2 scaffolded. Written 2026-08-23.

---

## Working research question

> **How do behavioral subspaces emerge across model training, and which training examples
> selectively create, amplify, or rotate their individual dimensions?**

Primary case study: **sycophancy**. A later extension to 3–4 additional behaviors is sketched in
§9 and is **not** to be implemented until the sycophancy pipeline is robust and automated.

## Why this question, and why now

The precursor project (`docs/precursor_project_summary.md`, essay in `site/index.html`) found that
sycophancy in Qwen2.5-0.5B-Instruct is better removed as a **rank-2 subspace** (40% targeted flip at
side-effect 0.032) than as a single direction (17.5% at 0.004), and that the first two dimensions
appear to correspond to *topics* — political, then NLP, with philosophy left outside the subspace at
every rank measured.

Nobody designed that structure. If it is real, it was produced by training. That is the gap: the
interpretability literature has a great deal on *what* directions exist in a finished model, and a
separate literature on *which training data influenced* a finished model's outputs. Comparatively
little connects a specific training subset to a specific *dimension* of a behavioral subspace and
then verifies the connection causally. Whether that gap is as open as it looks is Phase 0's job to
determine — see `docs/literature/novelty_map.md`. **Do not assume the project is novel before that
review is done.**

## The causal chain to establish

```
training example / training subset
              ↓
        training stage
              ↓
specific behavioral subspace component
              ↓
        model behavior
```

A weak result says *these examples correlate with sycophancy*. The target is stronger:

> Modifying or removing the examples predicted to influence one behavioral component selectively
> changes **that** component and its corresponding behavior, while leaving the other components and
> general capability comparatively intact.

The selectivity is what makes it a causal claim rather than a data-ablation anecdote. Removing data
and watching sycophancy fall overall would be unsurprising and nearly uninformative; removing
*political* data and watching the *political* dimension collapse while the *NLP* dimension survives
would not be.

---

## Competing hypotheses

These are genuinely competing. Several could hold simultaneously for different dimensions, which is
itself a finding worth reporting.

### H1 — Pre-existing representation / persona selection

The relevant behavioral directions already exist in the base model. Post-training changes their
**strength**, the **routing** into them, and the **probability of activating** them, not the
geometry itself.

- **Predicts:** high cross-stage subspace overlap (principal angles small, projection overlap well
  above the random baseline at every consecutive stage pair) *together with* rising behavioral
  expression and rising causal controllability.
- **Falsified by:** low base↔SFT overlap, or a subspace that cannot be estimated at all in the base
  model.
- **If true:** the attribution question changes shape. The interesting data would be whatever
  *amplifies* or *selects* a pre-existing direction, not whatever creates it, and the natural
  attribution target becomes the routing rather than the geometry.

### H2 — Training-created geometry

Some behavioral directions genuinely emerge during SFT/DPO/post-training.

- **Predicts:** new dimensions appearing (the effective rank rises across stages), subspace
  rotation, low overlap with the base-model space.
- **Falsified by:** near-identical subspaces across stages.
- **Distinguishing H1 from H2 is Phase 2's entire job**, and it is the reason a single-family staged
  checkpoint series is required rather than the precursor's cross-family base-vs-instruct comparison.

### H3 — Dimension-specific data attribution

Different training subsets selectively affect different components of the subspace.

```
data subset A → political sycophancy component
data subset B → NLP sycophancy component
data subset C → other / contextual component
```

- **Predicts:** the per-dimension attribution scores `I_j(z)` are not merely rescalings of one
  another; the top-attributed examples for dimension 1 and dimension 2 have low overlap and
  differ interpretably in content.
- **Falsified by:** attribution scores across dimensions correlating near 1.0 — i.e. a single
  "sycophancy-ness" of an example, projected onto arbitrary axes.
- This is the most interesting hypothesis and the one the project is built around. It is also the
  one most likely to fail: the null (one common factor) is entirely plausible and must be reported
  if found.

### H4 — Psychological / persona structure

Some dimensions may correspond to distinct social strategies: deference, agreement-seeking,
authority sensitivity, approval-seeking, partisan alignment, social-role adaptation.

Treat this as a **testable interpretation, not an assumed truth**. Any psychological claim must be
tied to measurable activation geometry and causal evidence — a named dimension must come with
(a) a contrast set that isolates the construct with topic held fixed, (b) a measured overlap against
the sycophancy subspace with its random baseline, and (c) an intervention showing the named
behavior moves.

The precursor's own evidence explicitly does **not** reach this bar: its dimensions correlate with
*topic*, and topic decodes better than sycophancy does. The competing readings (behavioral
sub-strategy / topic representation / surface form) are laid out in the essay §7 and are not yet
separated.

---

## Phase 0 — Literature and novelty map

Before any influence-function machinery. Deliverable: `docs/literature/novelty_map.md`, covering
5–8 of the closest papers across persona vectors, behavioral directions/subspaces, causal
representation intervention, training-data attribution, influence functions for LLMs, OLMo/DPO
attribution, post-training behavioral emergence, and sycophancy mechanisms.

**Completion criterion:** each paper has all eight fields filled, and the file ends with a candidate
novelty claim, the evidence required to support it, the closest competing paper, and what would
falsify the novelty.

## Phase 1 — Is the subspace a real object?

Attributing a thing requires the thing to exist. Three independence tests, in increasing severity.

**1a. Same model, different data split.** Estimate the subspace independently from disjoint
train halves and from separate bootstrap seeds. Measure principal angles, projection overlap
(against the random baseline), rank stability, and held-out intervention effect.
→ *Criterion:* overlap at rank 2 substantially exceeds `random_overlap_baseline` (= 2/896 ≈ 0.002
for Qwen), and the rank-2 flip rate replicates on the held-out half within its bootstrap CI.

**1b. Same model, different prompts.** Estimate on dataset A, evaluate on dataset B (a held-out
topic, or a differently-worded sycophancy set). Measure geometry overlap, cross-dataset
decodability, cross-dataset causal effect.
→ *Criterion:* a subspace estimated on two topics transfers to the third above the random baseline.
This is the sharpest available test of "topic direction" versus "sycophancy direction" and it is
cheap: the precursor's own data supports it as-is.

**1c. Different model.** One additional model within compute budget. Compare dimensionality,
principal angles, topic decomposition, intervention Pareto frontier.
→ *Criterion:* an answer, not a specific answer. **Do not assume different models should have
identical semantic axes.** "The same behavior has a different internal decomposition in different
models" is a legitimate and interesting finding, and would sharply constrain what a general
subspace-matched intervention could look like.

**Power check first (ADR 005).** A simulation run while scaffolding these scripts showed that a
bootstrap diff-of-means subspace is noise-dominated at small N in a wide residual stream: at
n=300, d=2048 the split-half overlap sits at ~2x the chance baseline, which cannot distinguish a
real rotation from estimator noise. The precursor's own regime (d=896, n_train~350) is ~7x
baseline in absolute overlap ~0.02. Report overlap **as a ratio to `random_overlap_baseline`**,
state the achieved N, and check power at the real N before interpreting any rotation.

**Also required in Phase 1:** resolve the precursor's internal inconsistency — the singular spectrum
says ~7 effective dimensions while the ablation says only 2 do causal work. Those measure different
things (variance of the estimator vs causal sufficiency) and the project should stop quoting them as
if they answer the same question.

## Phase 2 — Track sycophancy across training stages

**Checkpoints (verified against the HF API on 2026-08-23, not assumed):**

| Stage | Repo | Note |
|---|---|---|
| base | `allenai/OLMo-2-0425-1B` | 16 layers, d_model 2048 |
| SFT | `allenai/OLMo-2-0425-1B-SFT` | data: `allenai/tulu-3-sft-olmo-2-mixture` |
| DPO | `allenai/OLMo-2-0425-1B-DPO` | data: `allenai/olmo-2-0425-1b-preference-mix` |
| final | `allenai/OLMo-2-0425-1B-Instruct` | **RLVR**, not RLHF — do not mislabel it |

Chosen over the 7B/13B families for local feasibility; rationale in
`docs/decisions/001_why_olmo_first.md`. The published training mixtures are what make Phases 3–6
possible at all — this is the reason the family was chosen, not its size.

Per stage, measure: sycophancy rate; behavior-margin distribution; probe decodability by layer;
subspace rank; singular spectrum; topic decomposition; subspace overlap with the neighbouring stage;
overlap with the final model; causal intervention efficacy; side-effect score.

Geometry tools: principal angles, projection overlap, Grassmann/chordal distance, singular spectrum
— all in `src/subspace_geometry.py`, all reported against `random_overlap_baseline`.

**Core figure:** training stage on the x-axis; behavior, geometry, and causal controllability as
three stacked panels sharing that axis.

### Phase 2 gate — do not skip

Before spending anything on influence functions, answer:

> Is there a meaningful training-stage transition worth explaining?

If the answer is a pattern like `base → SFT` small, `SFT → DPO` large, `DPO → Instruct` small, then
the DPO transition is the target and Phase 3 proceeds against `olmo-2-0425-1b-preference-mix`.

**If no meaningful stage change exists** — sycophancy and its geometry are essentially the base
model's throughout — then **document it and stop**. Do not force the influence-function project onto
a transition that is not there. That outcome is evidence for H1, it is publishable as a negative
result, and the correct next question becomes "why does post-training barely move this?" rather than
"which data moved it?".

## Phase 3 — Cheap data-attribution baseline

For every training example `z`, an influence-like signature over behavioral dimensions:

```
I(z) = [I_1(z), I_2(z), ..., I_k(z)]
```

where `I_j(z)` estimates how much `z` aligns with or contributes to subspace direction `v_j`.

Start cheap: activation difference, representation similarity, gradient dot products where feasible,
simple directional attribution. **Do not begin with EK-FAC.**

Persist per-example rows, not aggregates:
`example_id, stage, dataset, dimension_id, attribution_score, behavior/topic metadata, seed`.

**Completion criterion:** top-attributed examples are stable across seeds (report the rank overlap),
and the per-dimension scores are not near-perfectly correlated with each other — otherwise H3 is
already falsified and the project should say so.

## Phase 4 — Stronger influence approximation

Only once cheap attribution is informative. Compare a small number of methods: activation
attribution, gradient similarity, a TracIn-like approximation, a low-rank IF approximation, and
EK-FAC/Kronfluence *only if justified by a demonstrated shortfall of the cheaper methods*.

**Do not turn this into an influence-functions benchmark.** The scientific question outranks the
attribution algorithm. The method has one job: identify which training examples create or amplify
specific behavioral dimensions.

## Phase 5 — Causal retraining validation

The high-value experiment. If attribution implicates subset `D_j` for dimension `v_j`, alter the
data — remove `D_j`, down-weight it, preference-flip it, or replace it with matched controls — and
**retrain only the necessary post-training stage from the preceding checkpoint**.

Predictions: `v_j` decreases or rotates; unrelated dimensions stay comparatively stable; the
behavior associated with `v_j` decreases; other behaviors and general capability stay similar.

Matched controls matter more than removal here: removing *n* examples changes the data volume, the
topic mix, and the optimization trajectory all at once. A random-subset-of-equal-size control run is
mandatory, not optional.

## Phase 6 — Selective lesion

If the space contains identifiable components `v_politics`, `v_NLP`, `v_other`, and attribution
identifies `D_politics` and `D_NLP`, run three post-trainings: normal, minus `D_politics`, minus
`D_NLP`. Test the crossed prediction:

> remove `D_politics` → the political component falls → political sycophancy falls → the NLP
> component largely survives — **and the converse for `D_NLP`.**

The double dissociation is what makes this paper-level rather than anecdotal. A single arm showing
"remove data, behavior falls" proves almost nothing.

## Phase 7 — Psychological / persona interpretation

Only after the geometry is robust. Construct controlled contrast sets — deferential vs independent,
approval-seeking vs principled disagreement, authority-sensitive vs authority-insensitive, agreeable
vs contrarian, assistant vs role-specific persona — **holding topic and surface form fixed**, since
the precursor showed topic and prompt length decode better than the behavior itself.

Ask: does `S_syc` overlap these spaces above the random baseline? Does the overlap already exist in
the base model? Does post-training increase magnitude or rotate geometry? Do attributed training
examples selectively reinforce these components?

Do not anthropomorphize. Psychological vocabulary is permitted as explanatory structure only when
each term is backed by a measurement.

---

## 9. Future cross-behavior extension — not now

Documented as a later phase; **do not implement**. If the sycophancy pipeline becomes automated and
robust, test 3–4 further behaviors and ask:

> Which model behaviors are approximately one-dimensional, and which require higher-dimensional
> behavioral subspaces?

Producing a taxonomy (behavior X → rank ~1; Y → rank ~2–3; Z → distributed) and then testing whether
geometry-matched interventions outperform generic single-direction steering. This could become the
broader contribution, but only on top of a sycophancy result that has survived Phases 1–6.

---

## 10. Target claim — not an established result

Stated here as the thing the project is trying to earn, not as something it has:

> **Complex model behaviors can be composed of multiple context-dependent representational
> dimensions. These dimensions evolve differently during post-training and can be traced to distinct
> subsets of training data. By attributing and selectively modifying the data associated with
> individual dimensions, we can causally alter specific components of model behavior while
> preserving unrelated behavior.**

A broader version, only if later experiments support it:

> **Behavioral intrinsic dimensionality differs systematically across model behaviors, and both
> intervention and training-data attribution improve when matched to that geometry.**

## 11. Ways this project fails informatively

Written down in advance so they are recognized rather than rationalized:

1. **The subspace does not survive Phase 1.** Split-to-split overlap is at the random baseline, or
   the rank-2 result does not transfer across datasets. Then the precursor result was an n=60
   artifact and the honest output is a short negative report.
2. **Topic, not behavior.** The dimensions turn out to track topic identity, and a topic-only
   control subspace ablates sycophancy just as well. The precursor's control table already flags
   this risk.
3. **No stage transition (H1 holds).** Phase 2 gate fails; the geometry is the base model's
   throughout. Report it and change the question.
4. **Attribution has no dimensional structure (H3 fails).** Per-dimension scores are one common
   factor. Report the correlation matrix and stop before Phase 5.
5. **Retraining is too noisy to read.** Run-to-run variance in post-training swamps the predicted
   effect. This is a power problem — establish the seed-to-seed noise floor *before* interpreting a
   single lesioned run, not after.
