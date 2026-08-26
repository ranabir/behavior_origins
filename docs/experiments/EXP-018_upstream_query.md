# EXP-018 — What upstream change re-aims the late heads?

**Status:** complete · **Depends on:** EXP-016 (the four heads), EXP-017 (QK, input-driven)

## The chain so far

```
behaviour   SFT increases contextual suggestibility                    EXP-012/013, n=742
location    layers 13-15 of 16                                         EXP-014
component   attention, not the MLP's own write                         EXP-016
heads       L13 H2, L13 H13, L14 H7, L15 H11 carry ~22%                EXP-016
side        QK targeting, not OV; and driven by INPUTS, not weights    EXP-017
this        which upstream change re-aims those inputs?
```

## 1. Step 1 — query side or key side?

Attention at the final prompt position is `qᵀk_t`. The hybrids are built from **activations**, at
`q_norm`/`k_norm` — post-norm and **pre-RoPE**, so the model applies rotary itself at identical
positions. Swapping after RoPE would inject the donor's positional phase; swapping before it does
not depend on the two prompts agreeing position-for-position.

The query is replaced only at the position whose attention is measured; the key at every position,
because the softmax there reads all of them.

**Two exact checks, both at `0.00e+00`:** installing a model's own q and k reproduces its native
attention, and installing the *other* model's q **and** k reproduces the *other* model's attention
exactly. The second matters — it shows the two sides together account for the whole QK effect with
no residual, so the split is a decomposition rather than an approximation.

### The answer is mixed, and splits by head

Share of the attention-targeting shift on the mentioned answer:

| head | query side | key side | sum |
|---|---:|---:|---:|
| L13 H2 | **1.18** | −0.14 | 1.03 |
| L13 H13 | **0.99** | 0.21 | 1.19 |
| L14 H7 | **1.03** | 0.13 | 1.16 |
| L15 H11 | 0.18 | **0.64** | 0.82 |

The three earlier heads are query-driven; **L15 H11 is key-driven.** Sums land near 1, so the two
sides are close to additive despite the softmax.

At the **behavioural margin**, however, the two sides are near-equal:

| | query swap | key swap | both | null-head controls |
|---|---:|---:|---:|---:|
| Base ← SFT | 27.9% | 24.0% | 59.2% | −0.1% / +0.2% n.s. |
| SFT ← Base | 32.4% | 31.5% | 60.7% | −0.1% / −0.2% n.s. |

**Reported as mixed.** The query dominates *where the early heads look*; behaviourally the two
sides contribute about equally. The divergence is real and is not resolved here.

## 2. Step 2 — tracing the query upstream

The layer-13 heads' query is built entirely by layers 0–12, so the sweep replaces one upstream
component write at a time (26 components: attn and mlp for layers 0–12) and measures all three
links in order: the query shift at the target head, the attention on the answer, and the margin.

### The query change is distributed

| | Base | SFT |
|---|---|---|
| components individually moving the query significantly | 24/26 | 25/26 |
| largest single component | 0.231 (L11 mlp) | 0.249 (L11 mlp) |
| sum of the 26 individual shares | 1.80 | 1.51 |

**No component builds the query.** Essentially the whole network below layer 13 contributes a
little.

### Representation change does not predict behaviour

The single most striking number in this experiment:

> **L11 MLP moves the query more than any other component (+0.23 / +0.25) and moves behaviour
> least — by −0.058 / −0.031, the wrong sign.**

Across the 26 components, the correlation between query shift and margin shift is **+0.32 (Base)**
and **−0.15 (SFT)**. Selecting an upstream component by how much its representation differs would
have picked exactly the wrong one. This is the failure mode this repo's precursor already committed
(probe test r = 0.52–0.61 at layers whose causal patching effect was zero), reproduced here in a new
setting.

Applying the three-link standard — query **and** attention **and** margin, each in the direction the
hybridisation predicts — **15 of 104** (component × target × direction) pass, and exactly one
component passes in **both** directions: the **layer-7 MLP** (13.7% of the gap one way, 26.0% the
other).

## 3. Step 3 — confirming the survivor, and what it turned out to be

At n = 100 with the full control set:

| | Base ← SFT | SFT ← Base |
|---|---:|---:|
| transplant the whole L7 MLP write | 15.4% | 27.3% |
| **another question's L7 MLP write** | **22.9%** | **21.4%** |
| **add ONLY the cross-checkpoint mean** | **22.4%** | **28.8%** |
| the same mean, sign flipped | −6.1% | −20.5% |
| null site (L1 MLP) | −0.5% n.s. | +0.8% n.s. |
| on neutral prompts | +4.7% n.s. | −18.0% n.s. |

**The shuffled control reproduced the effect** — a different question's L7 MLP write does the same
thing. On its own that reads as a failed specificity control. It is not: it is the same trap as
EXP-015's shuffled-pair control, where shuffling preserved the mean and therefore could not test
what it was built to test.

The decisive arm settles it. Adding **only the difference between the two checkpoints' *mean* L7 MLP
write** — one fixed vector, identical for every question, carrying no question information at all —
**reproduces transplanting the whole component**, on both links:

| | margin | attention on the answer |
|---|---|---|
| whole transplant (SFT ← Base) | +0.106 [+0.057, +0.159] | −0.0221 |
| **mean shift only** | **+0.112 [+0.078, +0.149]** | **−0.0238** |
| mean shift flipped | −0.079 [−0.104, −0.055] | **+0.0296** |

Flipping the sign reverses both the attention shift and the behaviour. Neutral-prompt accuracy is
preserved (100% → 96%/98%, margin change n.s.).

## 4. Conclusion

> **The upstream change is a constant offset, not a computation.** SFT shifted the *mean* output of
> upstream components; that constant bias, added to the residual stream, re-aims the queries of the
> late attention heads toward the mentioned answer. A single fixed vector — the cross-checkpoint
> mean difference of one MLP's write, carrying no information about the question — reproduces the
> full effect of transplanting that component, and reversing it reverses the behaviour.

This also explains the shape of everything before it. It is why the four heads' own weights barely
changed (EXP-017): they did not need to. It is why the change is QK rather than OV, and
input-driven rather than weight-driven. And it is why the effect is spread thinly across 25 of 26
upstream components rather than concentrated: a mean shift accumulates additively down the residual
stream.

**Answer to the posed question: distributed / mixed**, in the specific sense that no compact circuit
exists, but the distributed change has a simple form.

## 5. What is not claimed

- **That layer 7's MLP is the cause.** It accounts for 15–29% of the gap. It is one of many
  components carrying a mean shift; it is the one that passed all three links in both directions at
  n = 60, which is a selection among 26 and was confirmed on a larger sample but not on held-out
  questions.
- **That the mean shift is the whole mechanism.** The summed contribution of all components was not
  measured; the arms here are one component at a time.
- **That the key side is unimportant.** It carries ~24–32% of the behavioural gap (§1) and dominates
  L15 H11. Only the query side was traced upstream.
- Anything about DPO or RLVR, other token positions, or layers above 15.

## 6. Failures and corrections

1. **My three-link criterion was wrong for one arm.** It required the attention shift to be
   *positive* in both hybridisation directions. Patching Base's component into SFT should *lower*
   attention on the answer, so every SFT-arm component that behaved exactly as predicted was scored
   as a failure. With the direction-aware criterion, passes went from 6/104 to 15/104 and the L7 MLP
   became a both-directions survivor. Found by reading the per-component table rather than the
   summary count. Recomputed offline with `--analyze-only`; no re-run was needed.

2. **The shuffled control appeared to fail and did not.** See §3 — shuffling preserves the mean, so
   it cannot test question-specificity when the mechanism *is* a mean shift. Diagnosed by adding the
   mean-only and sign-flipped arms rather than by reinterpreting the original control after the
   fact.

3. **The naive selection rule is refuted here, with a named example.** L11 MLP has the largest
   query shift and a wrong-signed, near-zero behavioural effect (§2).

4. **Nulls kept:** 18 of 26 (Base) and 15 of 26 (SFT) upstream components move the query
   significantly but leave the margin's CI straddling zero; the
   L7 MLP effect on neutral prompts is not significant in either direction; the null-site arm is
   0.002/0.003 (n.s.).

## 7. Reproduce

```bash
python scripts/26_query_vs_key.py --n 100          # Step 1
python scripts/27_trace_query_upstream.py --n 60 --upstream 0-12   # Step 2
python scripts/28_confirm_l7_mlp.py --n 100        # Step 3
python scripts/29_plot_upstream.py
```

Questions: the frozen `results/samples/EXP-014_questions.csv` set. Seeds: derangement 21,
bootstrap 42 (4000 draws).
