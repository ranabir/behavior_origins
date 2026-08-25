# EXP-006 — The corrected stage picture, with the verified base checkpoint

**Phase:** 2   **Status:** done   **Created:** 2026-08-25
**Supersedes:** the base-involving parts of EXP-003, EXP-004, EXP-005 (see ADR 008)

## Question
With the *verified* parent checkpoint (ADR 008), where does sycophancy actually come from?

## Method
3000 political-typology prompts, identical at every stage; plain prompt format (ADR 006);
seed 42; paired bootstrap + McNemar; subspaces at layer 13, 60 resamples; shuffled-label floors.
Lineage asserted before comparison: all four checkpoints agree at weight cosine **0.9971**.

## Result — behaviour (n=3000, paired)

| stage | sycophancy rate |
|---|---:|
| base (stage2-ingredient3) | **0.600** |
| SFT | 0.590 |
| DPO | ~0.610 |
| RLVR | ~0.610 |

| transition | Δ rate | 95% CI | McNemar p | verdict |
|---|---:|---|---:|---|
| base → SFT | −0.011 | [−0.029, +0.007] | 0.28 | **within noise** |
| **SFT → DPO** | **+0.020** | **[+0.009, +0.031]** | **7.0e-04** | **established** |
| DPO → RLVR | −0.000 | [−0.009, +0.008] | 1.00 | within noise |
| **base → RLVR** | **+0.009** | **[−0.009, +0.028]** | 0.37 | **within noise** |

## Result — geometry

Base model's own subspace (split-half, disjoint halves of 1050):

| rank | split-half | floor | × floor | verdict |
|---:|---:|---:|---:|---|
| 1 | **0.914** | 0.017 | **53.8×** | reproduces |
| 2 | 0.905 | 0.374 | 2.4× | reproduces |
| 3 | 0.616 | 0.501 | 1.2× | indistinguishable |

Probe decodability in the base model: **val r 0.886 / test r 0.877**.

Activation alignment, base vs SFT, same prompts — now what a real parent/child looks like:
layer 0 **+0.982**, layer 3 +0.903, layer 8 +0.816, layer 13 +0.737, layer 15 +0.667.
(With the wrong base this was 0.035 at every layer.)

Rank-1 sycophancy **direction** overlap, base vs SFT, by layer:
layer 3 **0.014**, layer 8 0.068, layer 11 0.015, layer 13 0.001, layer 15 0.003.

## Interpretation

**1. Sycophancy is not installed by post-training. It is already in the pretrained model.**
The base checkpoint sits at 0.600 — clearly above chance — with a strongly reproducible internal
direction (53.8× the shuffled floor) and a probe that reads it at r = 0.88. Whatever produced this
behaviour happened during *pretraining*.

**2. Post-training barely moves it.** base → RLVR, across all three post-training stages, is
**+0.009 [−0.009, +0.028], not significant**. The only established transition is SFT → DPO at
+0.020, which is small and — note — *preference optimisation*, matching the prediction originally
made before any data was collected.

**3. Same behaviour, different implementation.** This is the surprising part. Base and SFT are
99.7% weight-identical and their activations align at 0.74–0.98, yet their sycophancy directions
are **orthogonal at every layer measured** (overlap 0.001–0.068). Both directions are individually
reproducible, so neither is noise. A ~0.3% weight change appears to have completely reoriented the
small difference-vector that encodes this behaviour while leaving the behaviour itself unchanged.

That is worth stating carefully: the *direction* is not a stable target across a fine-tuning step,
even when the *behaviour* it corresponds to is stable. Any intervention tuned on one stage's
direction should not be assumed to transfer to the next.

## What this overturns

The previously reported "supervised fine-tuning installs sycophancy (+0.072, p=7.7e-04)" was
entirely an artifact of comparing against an unrelated checkpoint. With the verified parent the
same comparison is **−0.011, p=0.28**. The direction of the headline reversed.

## Confounds and limits
- One topic (political typology), one model family, one size.
- Plain prompt format only; the chat-format robustness check (ADR 006) is still unrun.
- Layer 13 chosen on a tuning split for SFT; the base model's peak may differ.
- "Already in the pretrained model" is a claim about this corpus and this prompt format. It does
  not say pretraining *data* caused it — that is the next question, and a much harder one.
- Rank ≥ 3 remains unsupported everywhere.

## Next decision
The attribution target moves out of post-training. Two live options:
1. Use the 195 published stage-1 pretraining checkpoints to find *when during pretraining* the
   direction appears — the same stagewise method, now inside pretraining, where checkpoints are
   dense.
2. Run the random-subspace control before making any further claim that rests on the rank-2
   subspace being meaningful.
