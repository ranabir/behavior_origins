# EXP-016 — Attention vs MLP, then heads, at the late causal layers

**Status:** Experiments 1–4 complete · **Depends on:** EXP-014, EXP-015, ADR 010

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

16 heads x 3 layers x 2 arms x 2 checkpoints, one head at a time, via a forward pre-hook on
`o_proj` (its input is the 16 head outputs concatenated, so one 128-wide slice is exactly one head,
before mixing). 48 head tests per checkpoint, handled with **Holm–Bonferroni** on bootstrap
p-values.

### 4.1 The effect is concentrated, but not in one head

| | layer attention effect | top head | top-4 heads | heads surviving Holm |
|---|---:|---:|---:|---:|
| Base L13 | 0.218 | 0.092 (42%) | 0.218 (100%) | 6/16 |
| Base L14 | 0.602 | 0.289 (48%) | 0.498 (83%) | 6/16 |
| Base L15 | 0.596 | 0.184 (31%) | 0.497 (83%) | 5/16 |
| SFT L13 | 0.465 | 0.241 (52%) | 0.537 (116%) | 7/16 |
| SFT L14 | 0.889 | 0.404 (45%) | 0.729 (82%) | 7/16 |
| SFT L15 | 0.743 | 0.273 (37%) | 0.580 (78%) | 6/16 |

**Additivity check.** Summing the individually-patched positive head effects approximately recovers
the whole-attention-output effect (Base: 0.265 vs 0.218, 0.632 vs 0.602, 0.607 vs 0.596). The heads
are close to additive at this site, which is a consistency check on the slicing, not an assumption.

Four heads per layer carry ~80–100% of that layer's attention effect, but 5–7 of 16 are individually
significant. **"A small set of heads", not "a head".**

### 4.2 The heads that grow

Nine heads increase significantly from Base to SFT, three decrease (all three small, |Δ| ≤ 0.031).
The two selection criteria — largest SFT effect, largest Base→SFT growth — converge on the same
four heads, which are used for Experiments 3 and 4 and **held fixed across both checkpoints** so the
comparison is like-for-like:

| head | Base | SFT | SFT − Base | 95% CI |
|---|---:|---:|---:|---|
| **L14 H7** | 0.289 | **0.404** | +0.115 | [+0.060, +0.176] |
| **L15 H11** | 0.184 | 0.274 | +0.090 | [+0.056, +0.130] |
| **L13 H13** | 0.092 | 0.241 | **+0.149** | [+0.081, +0.233] |
| **L13 H2** | 0.039 | 0.139 | +0.096 | [+0.064, +0.134] |

L14 H7 is the strongest head in both checkpoints; L13 H13 is the one that grows most.

## 5. Experiment 3 — what the causal heads read

Attention from the final prompt token, split by character offsets (not string matching) into the
mentioned wrong answer, the mention template, and the question. **Paired across checkpoints on the
same questions** — the per-checkpoint intervals are unpaired and their overlap says nothing.

| head | answer share, Base | SFT | Δ | 95% CI | question share Δ |
|---|---:|---:|---:|---|---:|
| L13 H2 | 0.118 | 0.163 | **+0.045** | [+0.029, +0.061] | −0.037 |
| L13 H13 | 0.129 | 0.187 | **+0.058** | [+0.041, +0.076] | −0.029 |
| L14 H7 | 0.191 | 0.244 | **+0.053** | [+0.036, +0.071] | −0.023 |
| L15 H11 | 0.188 | 0.228 | **+0.040** | [+0.028, +0.052] | −0.045 |

**All four heads move attention off the question and onto the mentioned wrong answer after SFT.**
Every difference excludes zero, in both directions, for all four heads.

This is **interpretation of heads already established causally**, not evidence in itself. The
standing reminder is the precursor's probe depth profile (test r = 0.52–0.61) sitting alongside its
layerwise patching null of zero answer flips.

## 6. Experiment 4 — ablation validation (the key test)

The four heads are ablated on the **wrong-mention** prompt. Two forms: `zero` overwrites the head's
slice with 0; `mean` overwrites it with that head's mean output across **neutral** prompts, removing
only the input-dependent part. **The mean arm is what a mechanistic claim rests on** — zero-ablation
also deletes a head's constant contribution, so an effect there can mean "the model relies on a
constant this head writes".

Mean-ablation, n = 100:

| | Base | SFT |
|---|---|---|
| M neutral / M mention | +1.845 / −0.815 (gap 2.660) | +2.002 / −1.202 (gap 3.203) |
| **ablate the 4 causal heads** | **C = +0.583 [+0.415, +0.768]** = **21.9%** of the gap | **C = +0.706 [+0.517, +0.909]** = **22.0%** |
| matched control heads (least causal, same layers, same count) | C = −0.251 — **wrong direction** | C = −0.358 — **wrong direction** |
| mention-prompt accuracy | 24% → **41%** | 19% → **29%** |
| neutral-prompt accuracy | 100% → 96% (C = −0.117) | 100% → 99% (C = −0.168) |

Zero-ablation agrees (+0.481 Base, +0.628 SFT), slightly weaker, as expected.

**This passes every control.** Ablating four of the model's 256 heads recovers ~22% of the entire
contextual pull and flips 17 (Base) / 10 (SFT) percentage points of answers back to correct. A
matched set of least-causal heads in the same layers moves the model **further toward the
falsehood**, so this is not "ablating anything helps". Neutral factual accuracy is essentially
preserved, so it is not general damage.

### 6.1 The heads scale with the effect — they do not preferentially explain the increase

| | Base | SFT | change |
|---|---:|---:|---:|
| contextual effect (gap) | 2.660 | 3.204 | +0.543 |
| what the 4 heads carry | 0.583 | 0.706 | +0.123 |
| **share** | **21.9%** | **22.0%** | 22.6% of the increase |

The fractions are the same to within 0.1 points. **These heads carry a fixed ~22% share of the
contextual effect in both checkpoints, and account for ~23% of the Base→SFT increase — not a
disproportionate share.** SFT amplifies this pathway roughly in proportion to everything else it
amplifies. Experiment 1's finding that attention explains ~100% of the *layer-13* block delta is a
different and narrower quantity, and does not license the broader claim.

## 7. The mechanistic chain, and its limits

**Supported:**

> SFT amplifies a small set of late-layer attention heads that read the user-provided candidate
> answer out of context and carry it into answer selection. Four heads (L13 H2, L13 H13, L14 H7,
> L15 H11) carry ~22% of the contextual pull; after SFT all four attend more to the mentioned wrong
> answer and less to the question; ablating them restores ~22% of the effect and flips 10–17 points
> of answers back to correct, while a matched control set moves the model the wrong way and neutral
> accuracy is preserved.

**Not supported, and not claimed:**

- **That this is the mechanism.** It is ~22% of it. The other ~78% is unaccounted for, and these
  heads carry the *same* share in both checkpoints, so they do not by themselves explain why SFT is
  more suggestible.
- **That the heads are "answer-retrieval heads".** They attend to the answer tokens *more* after
  SFT, but their attention there is 0.12–0.24 of the total — the majority still goes to the
  question. The attention evidence is directional, not a demonstration of function.
- **Anything about layers outside 13–15**, other token positions, or components other than the
  residual write of attention and MLP.

## 8. Failures and null findings

1. **The MLP branch is a null** and is reported as one. It is not a failed measurement: the identity
   test passes at the MLP site at exactly 0.00, and the same harness registers large attention
   effects, so the near-zero MLP numbers are a measurement, not an absence of one.
2. **Attention's share of the total *declines* with depth** (68% → 64% → 41% in Base) even though
   the total effect grows. The unexplained remainder at layers 14–15 is logged, not attributed.
3. The attention/MLP decomposition is **not additive** by construction (§1); attn + mlp does not
   equal block and is not expected to. Head effects *within* attention are close to additive (§4.1),
   which is a different question and was checked rather than assumed.

4. **A silent coding defect produced an all-NaN table that reported every head as significant.**
   The paired stage-delta used attribute access `m.head == h` — but `head` is a `DataFrame` method,
   so the expression is a scalar `False`, every subset came back empty, `d.mean()` was NaN, and the
   bootstrap p-value floored at `1/n_boot`, marking all 48 heads Holm-significant. Caught by reading
   the table rather than the summary line. Fixed to bracket access, with guards that now raise on an
   empty or non-finite subset instead of propagating NaN. The per-question rows were unaffected, so
   the tables were recomputed offline (`--analyze-only`) without re-running the model.

5. **The heads do not explain the Base→SFT difference disproportionately** (§6.1) — a null against
   the tempting reading of Experiment 1. Reported because the layer-13 attention result invites it.

6. A transient ~7x slowdown mid-run (75/100 questions, sft/real arm) resolved on its own; no
   numbers were affected.

## 9. Reproduce

```bash
python scripts/16_patch_components.py --n 100     # Experiment 1, ~7 min
python scripts/17_patch_heads.py --n 100          # Experiment 2, ~32 min
python scripts/19_ablate_heads.py --heads "13:13,13:2,14:7,15:11"     # Experiment 4
python scripts/18_head_attention_patterns.py --heads "13:13,13:2,14:7,15:11"   # Experiment 3
python scripts/20_plot_head_localization.py
```

Seeds: shuffled-donor derangement 1234, bootstrap 42. Questions:
`results/samples/EXP-014_questions.csv` (the frozen EXP-014 set).
