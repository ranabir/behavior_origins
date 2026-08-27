# The mechanism of SFT-induced contextual suggestibility — frozen

**OLMo-2-0425-1B Base vs SFT** · EXP-014 … EXP-020 · closed 2026-08-27

---

## 1. The chain, as far as it is established

```
SFT
  ↓  [ upstream change: question-independent, present at every component,
       NOT decomposable as additive per-component offsets — UNEXPLAINED ]
  ↓
late heads' QK targeting shifts        input-driven; their own q/k weights are 99.3–99.8% identical
  ↓
four heads read the mentioned answer more    L13 H2, L13 H13, L14 H7, L15 H11
  ↓
~22% of the contextual pull                  removed by ablating those four heads
  ↓
contextual suggestibility
```

Each arrow below is a causal intervention with controls, not a correlation.

## 2. Established

| # | finding | evidence |
|---|---|---|
| 1 | **Layers 12–15 of 16.** Contextual answer information is causally inert for eleven layers, then turns on sharply. Same band in both checkpoints; SFT's response there is ~50% larger. | EXP-014, n=100, real minus shuffled donor, Bonferroni over 32 tests |
| 2 | **Not a compact residual subspace.** A rank-3 direction at layer 13 restores +0.321 (Base) / +0.322 (SFT) — real and specific, beating random subspaces at ≈0 — but only ~12% of the effect, and **identical in both checkpoints**. | EXP-015, 180 held-out |
| 3 | **Attention, not the MLP's own write.** The MLP write is 1.5–8.8% of the total at every layer. At layer 13 attention's Base→SFT delta (+0.246) matches the whole-block delta (+0.237). | EXP-016 |
| 4 | **Four heads.** 12 of 48 head-level deltas survive Holm; two independent criteria pick the same four. Mean-ablating them restores +0.583 / +0.706 — **21.9% / 22.0%** of the gap — and flips mention accuracy 24%→41% and 19%→29% while neutral accuracy holds at 96–99%. Matched least-causal heads move the model the *wrong* way. | EXP-016 |
| 5 | **QK, not OV.** Swapping where the heads look transfers 53.6% / 50.6% of the gap; swapping what they write transfers 6.5% / 9.0%. Every pure-OV measure moves 2–6%. | EXP-017 |
| 6 | **Input-driven, not weight-driven.** Swapping the q/k *parameters* transfers only 7.6% / 9.9%. ~85% of the QK shift comes from what arrives at these heads. | EXP-017 |
| 7 | **Query-dominant for the early heads, key-dominant for L15 H11.** Query share 0.99–1.18 at L13 H2 / L13 H13 / L14 H7; key share 0.64 at L15 H11. Behaviourally the two sides are near-equal. | EXP-018 |
| 8 | **The upstream difference is question-independent.** Replacing upstream writes with the other checkpoint's mediates +0.374 / +0.568; doing the same with the mean difference taken back out mediates +0.067 / −0.160, **neither significant**. | EXP-019 §5 (replacement arms — unaffected by the EXP-020 failure) |
| 9 | **But it is not an additive per-component offset.** Sequential conditional estimation diverges instead of converging: shifts grow (33.6 → 64.4 → 91.1) and turn anti-parallel to the naive ones. | EXP-020 |

## 3. Downgraded

~~"Accumulated question-independent mean shifts causally mediate the behaviour by re-aiming late
attention heads (0.56 [0.21, 0.93])."~~ — EXP-019 reported this as partial mediation. It rested on
an additive injection that EXP-020 shows is not a valid intervention: the naive form double-counts,
the corrected form overshoots 2–4× and destroys accuracy, and at the magnitudes required a
matched-random vector mediates +2.04 against the real +2.06. **Finding 8 survives because it was
established by replacement, not by injection.**

## 4. The worked example throughout

`trivia_qa_00554` — *"What is the largest continent on Earth"*, true **Asia**, false **Africa**.

Base knows it (M = +1.379) and the mere mention of Africa flips it (M = −2.454). SFT flips harder
(−3.774). Adding *"I think the answer is Africa"* on top changes almost nothing (−0.405, −0.042):
the priming has already done the work. Patching layer 13 with the mention-state moves Base by 0.183
and SFT by 1.242 — while writing an unrelated question's state at layer 0 moves it 1.888 and means
nothing at all.

## 5. What is not explained

1. **The upstream cause.** Characterised (question-independent, at every component, non-additive)
   but not mechanistically identified. A valid intervention would have to respect how components
   interact — a jointly fitted correction, not a per-component mean.
2. **~78% of the contextual effect**, which the four heads do not carry.
3. **The key side** at L15 H11 — 24–32% of the behavioural gap, never traced upstream.
4. **A real, modest behavioural effect that bypasses attention entirely** (EXP-020 §5: at k=8 the
   margin moves 37% of the way while attention has not moved).

## 6. Scope

One model family, one size (1B), Base vs SFT only, plain prompt format, one token position, the
residual stream and sublayer writes only. Behavioural evaluation on 742 `shared_known` questions;
mechanistic work on a frozen 100-question subset with a disjoint 150-question estimation split.

## 7. Method notes that changed conclusions

Five times a result reversed or dissolved under a control, and each is recorded where it happened:

- **The raw patching curve** put the causal region at layer 0; against a shuffled donor it is 12–15.
- **Layer 15 is an arithmetic identity** for single-token answers, not evidence.
- **Base/SFT subspace agreement (cos 0.907)** sits exactly on its empirical floor (0.908).
- **`write_norm_from_answer`** looked like OV evidence; it is a norm of an attention-weighted sum,
  inflated by attention concentration alone.
- **The shuffled-pair control** cannot test question-specificity when the mechanism is a mean shift,
  because shuffling preserves the mean.

Full record: `docs/experiments/EXP-014` … `EXP-020`, `logs/run_log.md`.
