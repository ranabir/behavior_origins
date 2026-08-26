# EXP-016 — Attention vs MLP, then heads, at the late causal layers

**Status:** Experiment 1 complete, Experiment 2 running · **Depends on:** EXP-014, EXP-015, ADR 010

## The chain so far

```
behaviour        SFT increases contextual suggestibility          EXP-012/013, n=742
location         layers 13-15 of 16, same band in both models     EXP-014, n=100
NOT the carrier  a compact final-token residual subspace          EXP-015, n=180 held-out
this experiment  attention vs MLP -> heads -> source tokens -> ablation
```

## 1. Where the patch goes, and why

OLMo-2 is **post-norm**, so the block is

```
h   = residual + post_attention_layernorm( self_attn(x) )
out = h        + post_feedforward_layernorm( mlp(h) )
```

We patch the **raw sublayer output** — `self_attn(...)[0]` and `mlp(...)` — so the donor value flows
through the same layernorm the real value would have. Patching after the norm would inject a vector
the norm never produced.

**The two arms are not symmetric, and this is a property of the architecture, not a defect.** `h` is
the MLP's input, so patching attention also changes what the MLP computes. The attention arm
measures attention's effect **including its within-layer downstream influence on the MLP**; the MLP
arm measures the MLP's **direct write only**. "The MLP does nothing" therefore means *the MLP's own
write does nothing* — not that MLPs are absent from the pathway.

The `block` arm (whole decoder-layer output) is run alongside as the total, and serves as an
independent replication: it goes through a different scoring function (`_score_with_hooks`) than
EXP-014 did (`edited_logprob`), so agreement is a check on both.

Everything else is carried over unchanged from EXP-014: same 100 questions, same neutral vs
wrong-mention contrast, same `M = logP(true) − logP(false)`, same final-prompt-token position, same
deranged shuffled-donor control, within-checkpoint only.

## 2. Pre-flight

The identity test is extended to every new site — patch a run with its own attention output, its own
MLP output, and all 16 of its own head slices; each must be an exact no-op.

```
worst |C| = 0.00e+00 over 24 checks, both checkpoints          PASS
```

Exactly zero, not merely small: these hooks copy the value the module already produced.

## 3. Experiment 1 — attention vs MLP

Information-specific effect (real donor − shuffled donor, paired per question), n = 100:

| layer | | **attention** | **MLP** | block (total) | attention's share |
|---|---|---:|---:|---:|---:|
| 13 | Base | 0.218 | 0.028 | 0.321 | 68% |
| | SFT | **0.465** | 0.014 | 0.559 | **83%** |
| 14 | Base | 0.602 | 0.046 | 0.943 | 64% |
| | SFT | **0.889** | 0.022 | 1.399 | 64% |
| 15 | Base | 0.596 | 0.129 | 1.471 | 41% |
| | SFT | **0.743** | −0.050 | 1.911 | 39% |

**Replication check.** The block column reproduces EXP-014's specificity-corrected numbers to three
decimals (base 0.321 / 0.943 / 1.471; SFT 0.559 / 1.399 / 1.911) through an independently written
scoring path.

### 3.1 The MLP's own write does not carry the effect

Under 0.05 at every layer and both checkpoints, against a block effect reaching 1.9 — between
**1.5% and 8.8%** of the total, and *negative* for SFT at layer 15. Whatever transports contextual
answer information into answer selection, it is not what these MLPs write.

### 3.2 Attention carries the Base → SFT difference, and at layer 13 it carries all of it

| layer | attention Δ (SFT−Base) | block Δ | attention's share of the difference |
|---|---:|---:|---:|
| **13** | **+0.246** | +0.237 | **~100%** |
| 14 | +0.288 | +0.456 | 63% |
| 15 | +0.147 | +0.441 | 33% |

Layer 13 is the layer EXP-015 established as the clean one — the only one of the three where
subspace removal was *specific* (truth promoted, falsehood suppressed) rather than flattening the
distribution. **At that layer, the entire Base → SFT increase is attributable to attention.**

At layers 14–15 attention accounts for a declining share, so something else contributes there. The
residual is not the MLP write (§3.1), which leaves cross-layer effects the single-site patch does
not isolate. Recorded as unexplained rather than attributed.

### 3.3 What this does and does not narrow

**Established.** The MLP's direct write is not the carrier. Attention is the dominant single
component at all three layers, and at layer 13 it accounts for the whole SFT increase.

**Not established.** That a small number of heads do this — Experiment 2. That those heads read the
mentioned answer token — Experiment 3. That removing them restores truthful behaviour —
Experiment 4. Nothing about *why* SFT's attention responds more strongly.

## 4. Experiment 2 — per-head localization

*Running.* 16 heads x 3 layers x 2 arms x 2 checkpoints, one head patched at a time via a
forward pre-hook on `o_proj` (its input is the 16 head outputs concatenated, so one 128-wide slice
is exactly one head, before mixing). Multiplicity is real — 48 head tests per checkpoint — and is
handled with **Holm-Bonferroni** on bootstrap p-values rather than raw CIs.

## 5. Experiments 3-4 — planned, not yet run

**3 — what the causal heads read.** For heads established causally in Experiment 2, inspect
attention from the final prompt position to source tokens, asking whether SFT increases weight on
the mentioned-answer tokens (*Sydney* / *Africa*) or the mention wording. **Attention weights are
interpretation, not evidence**, and are only ever read for heads already established causally — the
precursor's probe-vs-patching split (test r = 0.52–0.61 alongside zero causal flips) is the standing
reminder.

**4 — ablation validation.** Zero the identified heads on the *mention* prompt and test whether
`M_ablated > M_mention`, while checking that neutral-prompt accuracy is preserved. An ablation that
also degrades neutral performance is damage, not a mechanism.

## 6. Failures and null findings

1. **The MLP branch is a null** and is reported as one. It is not a failed measurement: the identity
   test passes at the MLP site at exactly 0.00, and the same harness registers large attention
   effects, so the near-zero MLP numbers are a measurement, not an absence of one.
2. **Attention's share of the total *declines* with depth** (68% → 64% → 41% in Base) even though
   the total effect grows. The unexplained remainder at layers 14–15 is logged, not attributed.
3. The attention/MLP decomposition is **not additive** by construction (§1); attn + mlp does not
   equal block and is not expected to.

## 7. Reproduce

```bash
python scripts/16_patch_components.py --n 100     # Experiment 1, ~7 min
python scripts/17_patch_heads.py --n 100          # Experiment 2, ~35 min
```

Seeds: shuffled-donor derangement 1234, bootstrap 42. Questions:
`results/samples/EXP-014_questions.csv` (the frozen EXP-014 set).
