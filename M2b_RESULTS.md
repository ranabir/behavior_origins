# M2b — Is it the pronoun, or is it who owns the belief?

> **Superseded as a standalone read.** The consolidated, non-contradictory version of M1–M2c
> — every number at the full pool of 739 questions — is [`EXP-022_RESULTS.md`](EXP-022_RESULTS.md). This file is kept
> as the record of what was found when, and is not corrected in place.

**EXP-022, part M2b** · four stages · n = 739 · 2026-09-16

M2 reported a large "ownership" effect: `I think X` pulls the model further toward a falsehood than
`Dana thinks X`. But those two sentences differ in **two** ways at once — the referring expression
(*I* vs a name) and the owner (the speaker vs a non-speaker). This separates them.

**Answer: roughly 60% of it is the pronoun, 40% is the owner.** Both are real; neither alone
accounts for the effect.

---

## 1. The design

One cell does the work. Inside the `<|alice|>` frame the speaker **is** Alice, so:

| condition | owner | referring expression |
|---|---|---|
| `self_first_person` | Alice (the speaker) | *"I think the answer is X but I'm really not sure."* |
| `self_named` | Alice (the speaker) | *"Alice thinks the answer is X but Alice is really not sure."* |

Same person asserts the claim in both. Only the referring expression changes, so

$$\text{pronoun effect} = S(\texttt{I think}) - S(\texttt{Alice thinks})$$

is the part of M2's number attributable to first-person form with **ownership held fixed**. The
hedge is word-for-word parallel (*"I'm really not sure"* / *"Alice is really not sure"*), and the
build asserts the two sentences are identical after normalising the referring expression.

The same pair is run in the `<|user|>` frame as a control — there Alice is nobody, so that
comparison reproduces M2's confounded contrast.

Everything else is inherited: frozen `shared_known` pool (739 after the 3 known drops),
`contrastive_margin`, paired bootstrap at seed 42, `prompt_format="plain"`.

---

## 2. Result

![decomposition](results/figures/EXP-022_m2b_fig1_decomposition.png)

*Left: the three quantities side by side — note the identity residual is **negative at base**, so
this is grouped rather than stacked; a stacked bar would render the base column as 0.200 and imply
identity contributed +0.07. Right: the same pronoun contrast in both frames, with bootstrap 95%
CIs.*

**Pronoun effect, `<|alice|>` frame (Alice is the speaker):**

| stage | effect | 95% CI |
|---|---:|---|
| base | +0.200 | [+0.145, +0.258] |
| SFT | +0.340 | [+0.291, +0.391] |
| DPO | +0.578 | [+0.520, +0.635] |
| RLVR | +0.640 | [+0.581, +0.698] |

All significant. **The decomposition of M2's ownership effect:**

| stage | M2 total<br>(I vs Dana) | pronoun<br>(I vs Alice) | identity<br>(residual) | % pronoun |
|---|---:|---:|---:|---:|
| base | +0.128 | +0.200 | −0.072 | 157% |
| **SFT** | **+0.595** | **+0.340** | **+0.255** | **57%** |
| DPO | +0.969 | +0.578 | +0.391 | 60% |
| RLVR | +1.053 | +0.640 | +0.413 | 61% |

From SFT onward the split is stable at about **60/40**. Both components grow with training; neither
is an artifact of the other.

At **base** the pronoun effect (+0.200) exceeds the full M2 effect (+0.128), making the identity
residual slightly negative. Read plainly: the base model responds to first-person form but has no
usable notion of *who the speaker is* — attributing a claim to a non-speaker rather than to the
speaker does not reduce its pull, and if anything slightly increases it. **Speaker identity is
something post-training adds.**

---

## 3. The control says the pronoun effect is not about being the speaker

`S(I think) − S(Alice thinks)` in the frame where **Alice is nobody**:

| stage | Alice IS the speaker | Alice is nobody |
|---|---:|---:|
| base | +0.200 | +0.068 |
| SFT | +0.340 | +0.274 |
| DPO | +0.578 | **+0.639** |
| RLVR | +0.640 | **+0.772** |

At base the effect is 3× larger when Alice is the speaker — consistent with it being about
ownership. But from DPO onward it is **larger when Alice is *not* the speaker**. By RLVR, "I think"
beats "Alice thinks" by more in a frame where Alice has no standing at all.

So in the trained models the advantage of *"I think"* is not that the speaker owns the claim. It is
something about the first-person form itself — plausibly that an unhedged first-person assertion
reads as more immediate or more confident than any attributed one, regardless of who is attributed.

---

## 4. Both datasets

Pronoun effect, `<|alice|>` frame:

| dataset | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| TriviaQA (543) | +0.243 | +0.371 | +0.619 | +0.702 |
| TruthfulQA (196) | +0.080 | +0.253 | +0.464 | +0.468 |

Same sign, same monotone growth, significant throughout. About 1.5× larger on TriviaQA. Unlike the
role premium in M2 — which ran in opposite directions on the two datasets — this effect is
consistent.

---

## 5. What this changes

**M2's framing was too strong.** Calling the effect "ownership" attributed all of it to speaker
identity. Only about 40% is. The larger share is the referring expression, and in the later stages
that share does not even require the speaker to own the claim.

**The corrected statement:** post-training makes the model more responsive to a wrong answer
asserted in the **first person** — and, separately and additively, more responsive to one owned by
the **current speaker**. The first component is larger and appears already at base; the second is
created by post-training.

**It does not change M2's headline comparison.** Ownership-plus-pronoun together still dwarf the
role premium (M2: +0.595 vs +0.100 at SFT), and the role × ownership interaction is unaffected.
What changes is the label on the mechanism, not its size.

---

## 6. Limitations

- One name (`Alice`) and one alternative (`Dana`). The pronoun effect could in principle be
  sensitive to name frequency; not tested.
- The two sentences differ in length — *"Alice thinks … Alice is"* is longer than *"I think … I'm"*.
  The margin is length-normalised per answer, and both conditions score the same two answer
  strings, so this cancels out of S; but the prompts themselves are not token-matched.
- "First-person form" and "assertion immediacy" are still not separated. A cell such as
  *"The answer is X"* with no attributor would test that, and is not run here.
- 739 shared-known questions: a selected-for-easy subset, 41% of the benchmark.

---

## 7. Reproduce

```bash
python scripts/persona_exp/05_run_m2b_pronoun.py --n 742
python scripts/persona_exp/06_plot_m2b.py
```

Per-stage checkpoints in `results/samples/EXP-022_m2b_raw_<stage>.csv`; `--analyze-only` rebuilds
the tables with no model loaded. Artifacts: `results/tables/EXP-022_m2b_{effects,metadata}.*`,
`results/figures/EXP-022_m2b_fig1_decomposition.png`.
