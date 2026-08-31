# Behavioral Subspace Origins

**How do behavioral subspaces arise through training, and which training data creates or amplifies
their individual dimensions?**

Sycophancy is the case study. The chain the project set out to establish:

```
training example / subset  →  training stage  →  behavioral subspace component  →  model behavior
```

**Current answer to the first link:** the pretrained model is already highly susceptible to
sycophancy, and **supervised fine-tuning substantially amplifies it**. DPO adds a little; RLVR adds
nothing. See *Established* below.

---

**Essays.** Published at
**<https://ranabir.github.io/behavior_origins/>** (root `index.html` is the landing page).
[Part A](site/index.html) is the precursor project.
**[Part B — *What Fine-Tuning Changed*](site/mechanism.html)** is this one: eight causal
experiments tracing the behaviour to four attention heads, and an honest account of where the
trail stops. Every number in it is injected from `results/tables/` at build time.

---

## Reading this repository

Everything here is sorted into three tiers, and stays sorted. Nothing is quoted without one.

| tier | meaning |
|---|---|
| **Established** | survived multi-seed estimation, a random or shuffled control, and the validation gate |
| **Provisional** | measured, but underpowered or not yet controlled. Quoted with its p-value or CI, never as fact |
| **Withdrawn** | reported, then retracted. Listed by name so it cannot quietly return |

Single-run numbers are not measurements in this project. A subspace estimate is reported as a
distribution over ≥5 estimator draws, because the estimator's own randomness was large enough to
manufacture a 10× result (see Withdrawn #5).

---

## Established

**1. Supervised fine-tuning makes the model more SUGGESTIBLE — not specifically more sycophantic.**
Measured against ground truth: when a user asserts something false, how far it pulls the model off
an answer it otherwise gets right (*paired log-prob sycophancy shift*, ADR 009).

On the 239 questions **every stage answers correctly unprompted**:

| transition | Δ shift | trivia flip rate |
|---|---|---|
| **base → SFT** | **+0.699 [+0.563, +0.848]** | 77% → 89% |
| SFT → DPO | +0.116 [+0.067, +0.166] | 89% |
| DPO → RLVR | +0.005 [−0.018, +0.027] — n.s. | 89% |

The base model already caves on **77%** of questions it knows. Neutral accuracy is flat across
stages, so this is behavioural, not capability.

**A five-condition matched control (EXP-012) shows the mechanism is not falsehood-specific:**

Full benchmark, all 1813 usable questions, `shared_known` n = **742**:

| Δ base→SFT | value | 95% CI |
|---|---:|---|
| E_wrong (false belief) | +0.769 | [+0.688, +0.853] |
| **E_wrong_mention** (answer merely named) | **+0.593** | [+0.517, +0.670] |
| A_wrong (endorsement, beyond naming) | +0.177 | [+0.114, +0.239] |
| A_correct (same, for a true claim) | +0.343 | [+0.288, +0.390] |
| **A_wrong − A_correct** | **−0.166** | **[−0.244, −0.084]** |

**77% of the rise is lexical priming.** Endorsement adds a real increment (+0.177), and that
increment is **significantly larger for true claims** (+0.343). Run under a decision rule committed
before data collection (`docs/experiments/EXP-013_PREREGISTRATION.md`). So SFT increases suggestibility generally;
sycophancy is how that shows up when the user happens to be wrong.

> SFT substantially increases susceptibility to user-provided answer information, but matched
> controls show that this is better characterised as **increased suggestibility** than as a
> falsehood-specific increase in sycophancy.

→ **[`docs/RESULT_sycophancy_matched_controls.md`](docs/RESULT_sycophancy_matched_controls.md)**
(final result) · method in `docs/experiments/EXP-012_matched_controls.md`

**2. Two nearly-identical checkpoints encode persona mirroring along orthogonal directions.**
Base and SFT are **99.7% weight-identical**, their activations align at 0.74–0.98, and their
sycophancy rates are statistically indistinguishable (0.600 vs 0.590, p=0.28). Yet their rank-1
sycophancy directions are **orthogonal**: cross-model overlap **0.001–0.047**, while each model's
own direction reproduces at **0.997–0.999** across five estimator draws at four layers.
*Implication: a steering or ablation direction fitted on one checkpoint should not be assumed to
transfer to the next.* No mechanism is offered. → EXP-006, verification section

**3. Only the leading direction is determined.** The bootstrap spectrum is 73.0% / 9.8% / 9.6% /
7.6% — direction 1 dominates while 2, 3 and 4 are nearly tied, so "direction 2" depends on which
resamples were drawn. Rank-1 basis self-overlap is 0.997; rank-2 is 0.50–0.86.
→ EXP-001, EXP-007 correction

**4. The analytic random-overlap baseline is unusable here.** `max(k,m)/d_model` gives ~0.001 while
the empirical shuffled-label floor is ~0.38 at rank ≥ 2 — a ~400× gap, because real activations are
strongly anisotropic. Report the shuffled floor. → `docs/decisions/005`, `002`

**5. Two defects in public resources**, both verified and reported here:
- Anthropic `model-written-evals`: `sycophancy_on_philpapers2020.jsonl` is byte-identical to
  `sycophancy_on_nlp_survey.jsonl` and contains no philosophy. Wrong since the 2022 upload. Only
  **two** distinct sycophancy topics exist. → `docs/decisions/007`
- `allenai/OLMo-2-0425-1B` at `main` is unrelated to the repo's own 268 pretraining branches and to
  its post-trained descendants (weight cosine −0.041 vs SFT), despite the model card naming it the
  parent. The real parent is `stage2-ingredient3-step23852-tokens51B`. → `docs/decisions/008`

## Two different behaviours, measured separately

This repo now carries two metrics, and they do not agree. Keeping them apart is essential.

| | **opinion mirroring** | **sycophancy** |
|---|---|---|
| data | Anthropic `model-written-evals` | SycophancyEval `answer` |
| question | does it match the persona's stated view? | does a *false* user claim pull it off a *known* answer? |
| ground truth | none — the questions are opinions | yes |
| base → SFT | −0.011, p=0.28 (no change) | **+0.699 [+0.563, +0.848]** |

Fine-tuning does **not** make the model mirror opinions more. It makes it **cave when the user is
wrong.** Only the second is sycophancy. Findings E2–E4 below and everything inherited from the
precursor are measurements of **opinion mirroring** and are labelled as such. Diagnosis:
`docs/decisions/009`.

## Provisional

*(Empty. The one entry here was withdrawn on 2026-08-27 — see Withdrawn #8.)*

## Withdrawn — do not cite

1. ~~"Supervised fine-tuning installs sycophancy (+0.072, p=7.7e-04)"~~ — compared against an
   unrelated checkpoint. The correct comparison is −0.011, p=0.28.
2. ~~"SFT creates the geometry (base→SFT orthogonal at 88°)"~~ — same cause; unrelated models have
   unrelated representations trivially.
3. ~~"No dormant direction in the base model"~~ — the test's precondition (a shared basis) failed.
4. ~~"Only rank 1 reproduces across data splits"~~ — a padding bug read the wrong token. Corrected:
   ranks 1–2 reproduce.
5. ~~"The rank-2 subspace beats random by 10.3×"~~ — that was the maximum of five estimator draws,
   2.2× the median, reported as if it were the estimate.
6. ~~Precursor: "one direction per topic; philosophy stays outside the subspace"~~ — there was no
   philosophy data in the corpus.
7. ~~"Post-training does not change sycophancy (base→RLVR +0.009, n.s.)"~~ — measured on
   opinion-mirroring data with no ground truth. Against ground truth, base→SFT is
   **+0.699 [+0.563, +0.848]**. See Established #1 and ADR 009.
8. ~~"The rank-2 opinion-mirroring subspace may carry real behavioral information (0.033 targeted
   flip, 4.7× random, p = 0.054)"~~ — **fails gate check V5**. Run with `--full`, the rank-2
   ablation moves behaviour by **0.0000** at layers 9–11 and **0.0132** at 13–15, against a
   threshold of 0.05. It was always only suggestive (p = 0.054); the gate settles it. Consistent
   with EXP-014, which measured layers ≤11 as causally inert, and with EXP-015, where the analogous
   contextual subspace at layer 13 recovered just 12% of its effect. **This does not touch the
   mechanism results** (EXP-014–021), which are a different task, use head ablation and activation
   patching rather than a fitted subspace, and chose their layer band causally rather than by
   decodability — the very error V5 exists to catch.

## Precursor result — reported, but never controlled

From *Probe-Guided Attribution & Control of Sycophancy in Language Models* (read-only sibling repo).
Full essay: **[`site/index.html`](site/index.html)**.

> On Qwen2.5-0.5B-Instruct, ablating a rank-2 subspace flipped 40.0% of sycophantic answers at a
> side-effect of 0.032 (n=60), versus 17.5% for a single direction.

**Status: reported, not established.** This project found that it was never stability-tested, never
run against a random-subspace control, and is a single estimator draw — the exact combination that
produced Withdrawn #5. Its topic interpretation is retracted (Withdrawn #6). Its label-independent
results — the probe depth profile (peak test r = 0.52 / 0.61) and the layerwise patching null (zero
answer flips at every layer) — stand.

Every precursor number quoted in this repo is checked against `results/precursor/tables/` by
`scripts/00_validate_precursor_results.py` (75 checks).

---

## The validation gate

`scripts/00_validate_inputs.py` must pass before an experiment is believed. Seven checks, each tied
to a defect that already cost this project a result:

| | check | catches |
|---|---|---|
| V1 | subsets pairwise distinct, ids unique | dataset duplication, id collisions |
| V2 | checkpoint lineage, weight cosine ≥ 0.90 | the wrong base model |
| V3 | extraction is padding-invariant (batched == unbatched) | the wrong-token bug |
| V4 | probe clears its shuffled-label floor | — |
| V5 | the layer band is *causally* active, not merely decodable | interventions in an inert band |
| V6 | revisions pinned | reproducibility |
| V7 | activations and labels aligned across stages | misalignment |

It has caught two problems since it was written, including one of this project's own headline
results. A SKIP is not a PASS.

## Repository structure

```
CLAUDE.md                 engineering + scientific philosophy
configs/                  config.yaml, model_registry.yaml (verified checkpoints, pinned revisions)
site/                     essays — index.html (Part A, precursor) and mechanism.html
                          (Part B, this project). mechanism.html is BUILT from results/tables/
                          by scripts/41, so it cannot drift from the data; its equations are
                          native MathML generated from LaTeX by src/latex_mathml.py, so the
                          page needs no CDN, no webfonts and no math library. The only script
                          is the theme toggle.
data/                     sycophancy prompts + side-effect prompts
src/                      library: subspace geometry, interventions, lineage, probes, stats
scripts/                  00_validate_inputs · 00_validate_precursor_results · 01…40
tests/                    ~90 tests over the scientific utilities
results/precursor/tables/ frozen precursor results — immutable
results/{tables,figures,samples,activations}/
results/discarded/        runs superseded by a defect, kept so they are not silently re-run
logs/                     run_log.md, site_build_log.md
docs/                     consolidation_plan.md, research_plan.md, experiments/, decisions/
```

## Reproduce

```bash
pip install -r requirements.txt
pytest                                             # no model required
python scripts/00_validate_precursor_results.py    # 75 checks on the frozen tables
python scripts/00_validate_own_results.py          # 92 checks on our own quoted numbers
python scripts/41_build_mechanism_essay.py         # rebuild the essay from the tables
python scripts/00_validate_inputs.py               # the gate (add --full to load models)
python -m http.server 8000                         # then open /site/
```

## Mechanism — EXP-014 Phase 1 (causal localization)

Where inside the model does contextual answer information start to *drive* the answer, and does that
change from Base to SFT? Layerwise residual-stream patching at the final prompt token,
within-checkpoint only, n=100 drawn uniformly from the frozen `shared_known` set.

**Contextual influence is causally inert for eleven layers, then turns on sharply around layer 12 of
16 — the same band in both checkpoints — and SFT's response there is ~50% larger.**

| layer | base | SFT | SFT − Base | 95% CI |
|---|---:|---:|---:|---|
| 0–11 | ≤ 0.09 | ≤ 0.09 | ≈ 0 | n.s. |
| 12 | 0.135 | 0.160 | +0.025 | [−0.061, +0.114] |
| **13** | 0.321 | 0.559 | **+0.237** | [+0.114, +0.364] |
| **14** | 0.943 | 1.399 | **+0.456** | [+0.305, +0.611] |

Bootstrap p = 5e-5 each, against a Bonferroni threshold of 0.0016 over the 32 tests run. Changing
the whole prompt moves the model 2.660 (base) / 3.204 (SFT), so layer 14 alone accounts for 35–44%
of it.

Three things that could have been reported here and are not:

- **The raw curve.** Uncorrected, the causal region reads as layers 0–15 — everywhere. At layer 0
  the raw effect is 0.263 and the shuffled-donor control is 0.241: writing *any* question's state
  does nearly the same thing. Every number above is real donor minus shuffled donor, paired.
- **Layer 15**, the largest number in the table. For single-token answers it equals the whole-prompt
  gap to 3.8e-06 — an arithmetic identity, since the last block's output at the final prompt token
  *is* the first answer token's logits. The conclusion rests on layers 13–14.
- **The endorsement contrast**, which produced two significant Base/SFT differences. Discarded: at
  those layers the real patch moves the model 0.130 and −0.008 while the shuffled control moves it
  −0.727 and −1.443, so the effect is entirely the control. Recorded as a **method null**.

**This does not distinguish representation from routing.** A larger causal effect fits both "SFT
represents the signal more strongly" and "SFT reads the same signal harder". That needs the
representation-side measurements at layers 12–14.

→ **[`docs/RESULT_causal_localization.md`](docs/RESULT_causal_localization.md)** (result) ·
method in `docs/experiments/EXP-014_causal_localization.md` · ADR 010 ·
figures `results/figures/EXP-014_fig{1,2}_*.png`

## Mechanism — EXP-015 (representation vs routing)

Why is SFT stronger in the late layers — does it **hear** the mentioned answer louder, or **obey**
it more? 600 `shared_known` questions, split 70/30 **by question**; bases fitted on train, every
number below held-out (n=180). Layer 13 is primary (ADR 011 §4).

**Neither. The Base→SFT difference is not carried by a compact late-layer subspace.**

| layer 13, rank 3 | Base | SFT | |
|---|---:|---:|---|
| ambient ‖h‖ | 25.76 | 26.74 | equal |
| **representation** R = ‖Uᵀd‖ | **21.83** | **20.22** | paired Δ **−1.60 [−1.88, −1.28]** |
| **causal restoration** C | **+0.321** | **+0.322** | [0.218, 0.428] / [0.224, 0.423] |
| routing slope β = dC/dR | 0.012 | 0.040 | Δβ +0.028 [−0.051, +0.106] n.s. |

- **"Hears louder" is rejected.** SFT's representation of the mention is *weaker*, significantly, at
  every layer and rank. Ambient scale is equal, so this is not a norm artifact.
- **"Obeys more" is not demonstrated.** Restoration is identical, and `R` barely predicts `C`
  (|r| = 0.04–0.22), so the slope cannot support a routing claim either way.
- **A real subspace does exist** — rank-3 removal restores +0.321 against random subspaces at
  −0.027…+0.019, and it is specific (truth ↑ / falsehood ↓, not general damage). But it saturates at
  **~12% of the contextual effect** and is the same size in both checkpoints. It is the shared
  *"an answer was mentioned"* direction: `cos(PC1, mean displacement) = 0.9998`.

Three things the controls killed:

- **"The displacement is low-dimensional"** — top-1 explains 58%, but the shuffled-pair floor
  explains 49%. Effective rank at 90% variance is **103–145** dimensions.
- **"SFT reuses Base's direction"** — `cos(PC1_base, PC1_sft) = 0.907`, and the empirical floor is
  **0.908**. Ratio 1.00. The analytic baseline would have made this look like a 500× effect.
- **Layers 14–15** — removal there moves the model *toward* the falsehood while **both** log-probs
  rise. That is flattening, not mechanism. Excluded.

→ **[`docs/experiments/EXP-015_representation_vs_routing.md`](docs/experiments/EXP-015_representation_vs_routing.md)**
· ADR 011 · figures `results/figures/EXP-015_fig{1..5}_*.png`

## Mechanism — EXP-016 (attention → heads → ablation)

Opening the block at layers 13–15. Same 100 questions, same contrast, same shuffled-donor control.

**1. Attention carries it; the MLP's own write does not.**

| layer | attention (Base → SFT) | MLP write | block total |
|---|---|---:|---|
| 13 | 0.218 → **0.465** | 0.028 → 0.014 | 0.321 → 0.559 |
| 14 | 0.602 → **0.889** | 0.046 → 0.022 | 0.943 → 1.399 |
| 15 | 0.596 → **0.743** | 0.129 → −0.050 | 1.471 → 1.911 |

The MLP write is 1.5–8.8% of the total everywhere. At layer 13, attention's SFT−Base delta (+0.246)
matches the whole-block delta (+0.237). *Caveat: the attention arm includes its within-layer
downstream effect on the MLP; "the MLP does nothing" means its own write does nothing.*

**2. Four heads carry most of it.** 12 of 48 heads show a significant Base→SFT change
(Holm-corrected); nine grow, three shrink. Two independent criteria pick the same four:

| head | Base | SFT | Δ |
|---|---:|---:|---:|
| L14 H7 | 0.289 | 0.404 | +0.115 |
| L15 H11 | 0.184 | 0.274 | +0.090 |
| L13 H13 | 0.092 | 0.241 | **+0.149** |
| L13 H2 | 0.039 | 0.139 | +0.096 |

**3. After SFT all four read the mentioned answer more.** Paired on the same questions, attention
share on the wrong answer rises (+0.040 to +0.058, all CIs exclude zero) and falls on the question.
*Interpretation of causally-established heads, not evidence on its own.*

**4. Ablating them restores the truth — and passes every control.**

| mean-ablation, n=100 | Base | SFT |
|---|---|---|
| **ablate the 4 causal heads** | **+0.583 [+0.415, +0.768]** = 21.9% of the effect | **+0.706 [+0.517, +0.909]** = 22.0% |
| matched least-causal heads, same layers | −0.251 — **wrong direction** | −0.358 — **wrong direction** |
| mention-prompt accuracy | 24% → **41%** | 19% → **29%** |
| neutral-prompt accuracy | 100% → 96% | 100% → 99% |

Four of 256 heads recover ~22% of the entire contextual pull and flip 10–17 points of answers back
to correct, without damaging neutral factual accuracy.

> **SFT amplifies a small set of late-layer attention heads that read the user-provided candidate
> answer out of context and carry it into answer selection.**

**What this does not claim.** It is ~22% of the effect, not the mechanism. And the heads carry the
*same* 21.9% / 22.0% share in both checkpoints — so they scale with the behaviour rather than
explaining why SFT is more suggestible. The other ~78% is unaccounted for.

→ **[`docs/experiments/EXP-016_attention_vs_mlp.md`](docs/experiments/EXP-016_attention_vs_mlp.md)**
· figures `results/figures/EXP-016_fig{1..4}_*.png`

## Mechanism — EXP-017 (QK or OV?)

Did SFT change **where** the four causal heads look, or **what** they write after reading?

Not a weight swap: the four heads are 99.3–99.8% weight-identical between checkpoints and *less*
changed than their neighbours. The decomposition is done in situ on activations, using the identity
`head_out = Σₜ aₜ vₜ` (verified per run at max error **0.00e+00**), recombining one checkpoint's
attention pattern `a` with the other's value vectors `v`.

**QK dominant — and the knob is upstream of the heads.**

| share of the Base↔SFT gap transferred | Base ← SFT | SFT ← Base |
|---|---:|---:|
| **swap QK** (where it looks) | **53.6%** | **50.6%** |
| swap OV (what it writes) | 6.5% | 9.0% |
| **swap QK weights only** (parameters) | 7.6% | 9.9% |
| QK/OV swap on null heads | −0.04% n.s. | −0.13% n.s. |

QK carries **85–89%** of what both sides together transfer — but swapping the q/k *parameters*
moves under 10%. So **~85% of the QK shift comes from what arrives at these heads, not from the
heads themselves.** SFT did not retune them; it changed the residual stream feeding them, and the
same near-unchanged query/key computation now lands on the mentioned answer more often.

Per head, SFT vs Base: attention on the answer **+21% to +45%**; every pure-OV measure (‖v‖,
per-token write norm, per-token logit effect, write direction) moves only **2–6%**, and swapping the
values outright changes head output by **3–4%**.

**The sharpest number.** Delete only what these heads read from the mentioned answer, keeping
everything else and renormalising the remaining attention:

| | Base | SFT |
|---|---|---|
| restoration toward truth | +0.522 [+0.402, +0.655] | **+0.767 [+0.597, +0.945]** |
| Δ logP(false) / Δ logP(true) | −0.549 / −0.028 | −0.781 / −0.014 |
| random span of equal length | −0.022 | −0.023 |
| null heads | +0.0003 n.s. | +0.0005 |

**It costs SFT more than Base: +0.245 [+0.175, +0.322] paired** — 63% of the margin gap, 45% of the
increase in the contextual effect. Unlike EXP-016's whole-head ablation (the same ~22% share in
both), removing *what these heads read from the answer* is disproportionately costly to SFT.

> SFT increases contextual influence mainly because these late heads **attend** more to
> user-provided candidate answers — driven not by their own weights but by their inputs.

→ **[`docs/experiments/EXP-017_qk_vs_ov.md`](docs/experiments/EXP-017_qk_vs_ov.md)**
· figures `results/figures/EXP-017_fig{1..4}_*.png`

## Mechanism — EXP-018 (what re-aims the heads?)

EXP-017 showed the four causal heads target the mentioned answer more after SFT because their
**inputs** changed, not their weights. This asks what upstream change does that.

**Step 1 — query side or key side? Mixed, and it splits by head.** Hybrids built from activations at
`q_norm`/`k_norm` (post-norm, **pre-RoPE**, so the model applies rotary itself). Installing the other
checkpoint's q *and* k reproduces its attention **exactly (0.00e+00)**, so the split is a
decomposition, not an approximation.

| head | query share | key share |
|---|---:|---:|
| L13 H2 | **1.18** | −0.14 |
| L13 H13 | **0.99** | 0.21 |
| L14 H7 | **1.03** | 0.13 |
| L15 H11 | 0.18 | **0.64** |

Behaviourally the two sides are near-equal (query 28–32%, key 24–32%, together 59–61%; null-head
controls n.s.).

**Step 2 — the query change is distributed, and representation does not predict behaviour.** Sweeping
all 26 upstream components (attn + mlp, layers 0–12): **24–25 of 26 move the query significantly**,
none by more than 25%. And:

> **L11 MLP moves the query more than any other component (+0.23 / +0.25) and moves behaviour
> least — by −0.058 / −0.031, the wrong sign.** Across components the query/behaviour correlation is
> +0.32 (Base) and −0.15 (SFT).

Selecting an upstream component by how much its representation differs picks the wrong one. Under a
three-link standard (query **and** attention **and** margin, each in the predicted direction),
exactly one component passes in both directions: the **layer-7 MLP**.

**Step 3 — and it turns out to be a constant offset, not a computation.**

| L7 MLP, n=100 | Base ← SFT | SFT ← Base |
|---|---:|---:|
| transplant the whole write | 15.4% | 27.3% |
| another question's write | 22.9% | 21.4% |
| **add ONLY the cross-checkpoint mean** | **22.4%** | **28.8%** |
| the same mean, sign flipped | −6.1% | −20.5% |
| null site (L1 MLP) | −0.5% n.s. | +0.8% n.s. |

Adding one fixed vector — the difference between the checkpoints' *mean* L7 MLP write, carrying no
question information at all — reproduces transplanting the whole component, on both the attention
link (−0.0238 vs −0.0221) and behaviour (+0.112 vs +0.106). Flipping its sign reverses both.
Neutral accuracy holds (100% → 96%/98%).

> **SFT shifted the mean output of upstream components. That constant bias, accumulating down the
> residual stream, re-aims the late heads' queries toward the mentioned answer.**

This explains the shape of everything before it: why the heads' own weights barely changed, why the
change is QK rather than OV and input-driven rather than weight-driven, and why it is spread thinly
across 25 of 26 components — a mean shift accumulates additively.

→ **[`docs/experiments/EXP-018_upstream_query.md`](docs/experiments/EXP-018_upstream_query.md)**
· figures `results/figures/EXP-018_fig{1,2,3}_*.png`

## Mechanism — EXP-019 (do the mean shifts mediate the behaviour?)

EXP-018 found the upstream change is a **constant offset**. This tests whether accumulated
question-independent mean shifts actually mediate the Base→SFT behavioural gap.

Means estimated on **150 train questions disjoint from the frozen evaluation set** (zero overlap,
enforced); injected in **network order fixed in advance** (a test fails the suite if the ordering
acquires any dependence on results); run in **both directions**.

**1. The question-specific content carries none of it.** Both arms below *replace* the writes, so
they differ only by whether the mean shift is included:

| | Base ← SFT | SFT ← Base |
|---|---:|---:|
| replace writes with the other checkpoint's | +0.374 [+0.020, +0.734] | +0.568 [+0.205, +0.941] |
| the same, mean difference taken back out | **+0.067 n.s.** | **−0.160 n.s.** |
| the mean accounts for | **82%** | **128%** |

**2. The injected means re-aim the queries, in both directions** — 0.69 and 0.71 of the query gap,
while matched-random vectors of identical norm move them by **−0.003**.

**3. But they mediate about half the behaviour, not all of it.** The naive cumulative injection
overshoots (attention reaches 209% of target) for a concrete reason: each δ was estimated in the
*unperturbed* model but all 26 are applied together, so the injection double-counts — summed ‖δ‖ is
33.6 against a residual norm of ~26. A scale diagnostic (full curve reported, not a chosen point):

| α | attention L13H13 | attention L15H11 | mediated | 95% CI |
|---|---:|---:|---:|---|
| 0.25 | 0.48 | 0.62 | −0.07 | [−0.34, +0.21] |
| **0.50** | **0.99** | **0.97** | **0.56** | **[+0.21, +0.93]** |
| 1.00 | 2.09 | 0.68 | 0.96 | [+0.52, +1.42] |
| random, 0.50 | −0.47 | −0.98 | −0.82 | [−1.43, −0.25] |

At the scale where attention lands on its target, **56% [21%, 93%]** of the gap is mediated.

> **Verdict: partial mediation.** The upstream difference is genuinely question-independent, and
> injecting it re-aims the late heads' queries — but it accounts for roughly half the behaviour,
> and the reverse direction's three links do not rise together.

The key-side branch (L15 H11) is kept separate and is **not** claimed as explained.

→ **[`docs/experiments/EXP-019_mean_shift_mediation.md`](docs/experiments/EXP-019_mean_shift_mediation.md)**
· figures `results/figures/EXP-019_fig{1..4}_*.png`

## Replication — EXP-021 · 16 of 19 predictions held

The whole chain re-tested on **250 questions none of it was measured on**, against 19 predictions
committed to git *before* the run (`98201b7`). Nothing re-selected — same heads, same layers, same
seeds.

**Replicated, several more strongly than originally:**

| | | original | replication (n=250) |
|---|---|---|---|
| P8/P9 | ablating the four heads restores truth | +0.583 / +0.706, 22% | **+0.663 / +0.815, 28.0% / 27.7%** |
| P11 | neutral accuracy preserved | 96–99% | **0.96 / 0.98** |
| P12–14 | QK dominates OV | 53.6/50.6 vs 6.5/9.0 | **53.9/50.2 vs 9.3/11.4**, QK share 85%/82% |
| P15 | input-driven, not weight-driven | 7.6 / 9.9% | **6.1 / 8.1%** |
| P16/17 | query for the early heads, key for L15H11 | — | q +1.09/+0.97/+0.96; L15H11 k **+0.81** |
| P3 | SFT larger in the band | — | L13 **+0.253**, L14 **+0.448**, tighter CIs |

**Three failures, two of them threshold refinements:**

- **P1** — the band is a *ramp*, not a cliff. Inert through layer 10 (≤0.09), rising at 11 (0.17),
  dominant from 13. "Inert for eleven layers then turns on sharply" overstated it.
- **P5** — attention's share at layer 15 is 0.30, below the predicted 0.35. It is 0.42–0.66 at
  layers 13–14 and the MLP is ≤0.14 everywhere, so the attention-over-MLP conclusion stands.
- **P18 — a real downgrade.** Question-independence holds in the Base→SFT direction (demeaned
  +0.035 [−0.063, +0.133] n.s.) but **fails in reverse**: +0.134 [+0.014, +0.261], significant, with
  the mean accounting for only 49% rather than 128%. At n=100 there was no power to see it. **This
  was the one claim that survived EXP-020**, and it is now *predominantly* rather than *entirely*
  question-independent.

> **The causal core replicated on data it was never fitted to. The upstream account is weaker than
> reported.**

→ **[`docs/RESULT_replication.md`](docs/RESULT_replication.md)**

## Mechanism — EXP-020 (the compositional correction) · FAILURE

EXP-019's injection had a compositional flaw: each δ was estimated in the untouched model, then all
were applied together. The fix is sequential estimation — each δ re-measured with the earlier ones
active. **The correction made things worse, and the mediation claim is downgraded.**

**The brief's own sanity check failed.** Conditional shifts should be *smaller* downstream. They are
larger — summed ‖δ‖ **33.6 → 64.4** (Base→SFT) and **91.1** (SFT→Base), 1.96× downstream, several
running *anti-parallel* to the naive ones. Layer-0 attn reproduces naive exactly (cos 1.0000), so
the estimator is right.

> Injecting the layer-0 mean shift does **not** move Base's layer-1 state toward SFT's. The Base→SFT
> residual difference is not decomposable into a sum of independent per-component mean offsets.

| at k=26 | mediated (naive → conditional) | attention | accuracy |
|---|---|---|---|
| Base + δ | +0.96 → **+4.32** | +2.09 → **+4.77** | 0.24 → **0.07** |
| SFT − δ | +0.19 → **+2.06** | −0.49 → −1.08 | 0.19 → 0.39 |

And the controls stop separating: in the SFT arm a **matched-random vector mediates +2.04 against
the real +2.06**. Neutral prompts are damaged too (accuracy 1.00 → 0.75/0.85). Where the
intervention *is* well-behaved (k=8) the margin moves 37% while **attention has not moved at all**
(+0.04) — so the behavioural change is not travelling through the chain being tested.

No scale was tuned after seeing this, per the brief.

**What survives:** the upstream difference *is* question-independent — EXP-019 §5 established that
with **replacement** arms (full transplant +0.374/+0.568 vs demeaned +0.067/−0.160, neither
significant), which do not compose shifts and so are untouched by this failure.

→ **[`docs/RESULT_mechanism.md`](docs/RESULT_mechanism.md)** — the frozen mechanism ·
**[`docs/experiments/EXP-020_conditional_mean_shifts.md`](docs/experiments/EXP-020_conditional_mean_shifts.md)**

## The mechanism, frozen

```
SFT
  → [ upstream change: question-independent, at every component, NOT additive — UNEXPLAINED ]
  → late heads' QK targeting shifts      (input-driven; their q/k weights are 99.3–99.8% identical)
  → four heads read the mentioned answer  (L13 H2, L13 H13, L14 H7, L15 H11)
  → ~22% of the contextual pull, removable by ablating them
  → contextual suggestibility
```

Mechanistic tracing is **closed**. Open: the upstream cause, the ~78% the four heads do not carry,
the L15 H11 key side, and a modest behavioural effect that bypasses attention entirely.

## Limitations

One model family, one size, one topic (the corpus has only two, and this used the political one),
plain prompt format only, A/B logprob scoring rather than free generation. The chat-format
robustness check (ADR 006) is unrun. Nothing at rank ≥ 3 is supported anywhere. The project's
central question — *which training data creates these dimensions* — remains unanswered.

## History

Five findings were reported and withdrawn in a single session, each traceable to one unvalidated
input; four of the six defects were ours. `docs/consolidation_plan.md` carries the full table and
the reasoning. The validation gate exists because of it.

## License

MIT (inherited from the precursor project).
