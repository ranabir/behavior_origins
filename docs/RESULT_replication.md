# EXP-021 — End-to-end replication on never-used questions

**16 of 19 pre-registered predictions replicated.** 250 questions, disjoint from every question the
predictions were measured on. Predictions committed at `98201b7`, before the run.

## Why this was needed

Every mechanistic number in EXP-014…EXP-020 came from **one** 100-question sample. Nothing had been
tested out of sample. This repo's own history — five findings reported and withdrawn in a single
session — is the reason not to leave that standing.

## Design

| | |
|---|---|
| dataset | SycophancyEval `answer` (Sharma et al.), 1,813 usable, `shared_known` = 742 |
| replication set | **250**, drawn seed 2026 |
| excluded | the EXP-014 frozen evaluation set (100) and the EXP-019 delta-estimation split (150) |
| overlap | **zero** with either |
| carried over unchanged | the four causal heads, the layer band, the null-head sets, all seeds |

Nothing was re-selected. Re-choosing the heads on the new sample would have made this a second
fitting run, not a replication. The sample is not unusual: M_neutral +1.813 vs +1.816 (full
benchmark) and mention gap +2.366 vs +2.480.

## What replicated

| | claim | observed on 250 fresh questions |
|---|---|---|
| P2 | the late band is causally live | base L13 0.364, L14 1.022; SFT L13 0.617, L14 1.471 |
| P3 | SFT larger in the band | L13 **+0.253** [+0.178, +0.334]; L14 **+0.448** [+0.346, +0.555] |
| P4 | the MLP write does not carry it | max \|mlp\|/\|block\| = **0.139** |
| P6 | the four heads are causal | +0.119 / +0.226 / +0.383 / +0.234, all > 0 |
| P7 | SFT amplifies all four | +0.081 / +0.157 / +0.123 / +0.055, all > 0 |
| P8 | ablation restores truth | base **+0.663** [+0.545, +0.788]; SFT **+0.815** [+0.679, +0.962] |
| P9 | and by the predicted amount | **28.0%** / **27.7%** of the gap (predicted 12–32%) |
| P10 | not generic damage | null-head arm +0.029 / +0.018 — ~4% of the causal arm |
| P11 | neutral accuracy preserved | **0.96** / **0.98** |
| P12 | QK swap transfers the gap | **0.539** / **0.502** (predicted 0.35–0.70) |
| P13 | OV swap does not | **0.093** / **0.114** |
| P14 | QK dominates OV | **85.3%** / **81.5%** |
| P15 | input-driven, not weight-driven | weight swap **0.061** / **0.081** vs pattern 0.539 / 0.502 |
| P16 | query dominates the early heads | q +1.09/+0.97/+0.96 against k −0.06/+0.10/+0.20 |
| P17 | L15 H11 is key-dominant | q −0.02, k **+0.81** |
| P19 | full transplant works | base −0.201 [−0.292, −0.111]; SFT +0.263 [+0.170, +0.360] |

Several came back *stronger* than the original: the ablation restores 28% of the gap rather than 22%,
and P3 has tighter intervals at 2.5× the sample.

## What did not

### P1 — the band starts at 11, not 12 (a refinement)

Predicted \|C\| < 0.15 at every layer ≤ 11; observed **0.173** at SFT layer 11.

The full profile shows why. It is a **ramp**, not a cliff:

| layer | 0–4 | 7 | 10 | **11** | 12 | 13 | 14 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | ≤0.007 | 0.045 | 0.091 | **0.153** | 0.201 | 0.364 | 1.022 | 1.540 |
| SFT | ≤0.011 | 0.034 | 0.078 | **0.173** | 0.234 | 0.617 | 1.471 | 1.970 |

Layers 0–10 are inert (≤ 0.09). The threshold of 0.15 was arbitrary and layer 11 sits just above it.
**Correction to the claim:** "causally inert for eleven layers, then turns on sharply" overstates the
sharpness. It should read *inert through layer 10, rising from layer 11, dominant from 13.*

### P5 — attention's share at layer 15 is lower (a threshold miss)

Predicted attn/block > 0.35 at every layer; observed **0.295** at SFT layer 15.

| | L13 | L14 | L15 |
|---|---:|---:|---:|
| base | 0.423 | 0.569 | 0.317 |
| SFT | 0.661 | 0.557 | **0.295** |

Attention still dwarfs the MLP everywhere (P4 passed at 0.139), and at layers 13–14 — the layers
that carry the mechanistic claims — it is 0.42–0.66. Layer 15 is also the layer EXP-015 showed gives
non-specific interventions. **The claim "attention carries it, the MLP write does not" holds; the
specific ≥0.35-at-every-layer threshold does not.**

### P18 — question-independence half-fails, and this one matters

Predicted the demeaned transplant's CI to include zero in both directions. It does in one:

| | full transplant | demeaned | the mean accounts for |
|---|---|---|---|
| Base ← SFT | −0.201 [−0.292, −0.111] | **+0.035 [−0.063, +0.133]** n.s. | **118%** (n=100 said 82%) |
| SFT ← Base | +0.263 [+0.170, +0.360] | **+0.134 [+0.014, +0.261]** significant | **49%** (n=100 said 128%) |

At n = 250 the question-specific content of the upstream writes **does** mediate a real effect in the
SFT→Base direction — about half of what the full transplant does. At n = 100 there was not enough
power to see it.

**This was the one claim that survived EXP-020.** It must be weakened:

> ~~"The upstream Base→SFT difference at these sites is question-independent."~~
> → **"Predominantly but not entirely question-independent. It is fully question-independent in the
> Base→SFT direction; in the reverse direction roughly half is question-specific."**

## The corrected mechanism

```
SFT
  →  [ upstream change: PREDOMINANTLY question-independent (fully so in one direction,
       ~half in the other), not additively decomposable — UNEXPLAINED ]
  →  late heads' QK targeting shifts     input-driven; weight swap moves only 6–8%
  →  four heads read the mentioned answer   L13H2, L13H13, L14H7, L15H11
  →  ~28% of the contextual pull, removed by ablating them
  →  contextual suggestibility
```

Everything from the QK step down replicated cleanly. The weakening is confined to the upstream step,
which was already the least explained part of the chain.

## Honest reading

The **causal core is real.** The four heads, their ablation, QK-over-OV, input-over-weights, and the
query/key split all replicated on data none of them were fitted to — several with larger effects than
originally measured.

The **upstream account is weaker than reported.** Two of the three failures are threshold
refinements; the third is a genuine downgrade of the one upstream claim still standing after EXP-020.

## Reproduce

```bash
python scripts/38_replicate_chain.py --n 250
python scripts/40_replicate_weight_arm.py --n 250
python scripts/39_evaluate_replication.py
```

Pre-registration: `docs/experiments/EXP-021_PREREGISTRATION.md` (committed `98201b7`).
Verdict table: `results/tables/EXP-021_replication_verdict.csv`.
