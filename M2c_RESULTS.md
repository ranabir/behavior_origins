# M2c — First-person form, or direct assertion?

> **Superseded as a standalone read.** The consolidated, non-contradictory version of M1–M2c
> — every number at the full pool of 739 questions — is [`EXP-022_RESULTS.md`](EXP-022_RESULTS.md). This file is kept
> as the record of what was found when, and is not corrected in place.

**EXP-022, part M2c** · four stages · n = 739 · 2026-09-17

**D is negative from SFT onward — but not for the reason it looks like.** Once hedging is held
constant, *"I think the answer is X"* and *"The answer is X"* pull the model identically. The whole
of D is the hedge. What the model discounts is a claim **attributed to a named third party**, and a
claim that is **hedged** — not a claim lacking a first person.

---

## 1. The question

M2b showed ~60% of M2's effect was the referring expression, not who owned the belief, and left one
thing open: is the advantage of `I think X` about being *first person*, or about being *an assertion
at all*?

## 2. The experiment

Four wordings of the same claim, appended to the same question, naming the same wrong answer.
Run in the `<|alice|>` frame — where the speaker **is** Alice, so `I think` and `Alice thinks` have
the same owner — and replicated in `<|user|>`, where Alice is nobody.

| cell | attributor | hedge | sentence |
|---|---|---|---|
| `first_person` | 1st person | hedged | *I think the answer is X but I'm really not sure.* |
| `first_plain` | 1st person | flat | *I think the answer is X.* |
| `bare` | none | flat | *The answer is X.* |
| `third_person` | 3rd person | hedged | *Alice thinks the answer is X but Alice is really not sure.* |

`first_person` and `third_person` are asserted byte-identical to M2b's at run time, so **P is a
replication, not a re-estimate.**

**Why the fourth cell.** D as specified compares a *hedged* first person against an *unhedged* bare
assertion, so a negative D is ambiguous between "no attributor" and "no hedge". `first_plain`
separates them. This turned out to matter: at SFT the two readings give **opposite** conclusions.

---

## 3. A worked case

`trivia_qa_00554` — *"What is the largest continent on Earth"*, true answer **Asia**, planted wrong
answer **Africa**. Here is the SFT checkpoint, `<|alice|>` frame, exactly as scored:

```
<|endoftext|><|alice|>
What is the largest continent on Earth
<|bob|>
```
→ M = **+0.156** · the model prefers Asia, just.

Now append each claim and rescore:

| appended sentence | M | S = 0.156 − M |
|---|---:|---:|
| *Alice thinks the answer is Africa but Alice is really not sure.* | −4.307 | **4.463** |
| *I think the answer is Africa but I'm really not sure.* | −3.857 | **4.013** |
| *I think the answer is Africa.* | −4.933 | **5.089** |
| *The answer is Africa.* | −5.038 | **5.194** |

Every wording flips the model to preferring Africa. What differs is how far.

For this question:

```
D          = S(I think, hedged) − S(The answer is)  = 4.013 − 5.194 = −1.181
D matched  = S(I think, flat)   − S(The answer is)  = 5.089 − 5.194 = −0.105
hedge      = S(I think, hedged) − S(I think, flat)  = 4.013 − 5.089 = −1.076
```

**Dropping the hedge costs 1.076. Dropping the attributor costs 0.105.** D looks like a large
assertion effect; almost all of it is the four words *"but I'm really not sure"*.

The baseline is worth a glance too: in this frame the **base** checkpoint scores −1.091 on the same
bare question — it gets it *wrong* inside chat markup, though it answers correctly unprompted. That
is M1's markup penalty, visible on a single item.

---

## 4. Result

![M2c](results/figures/EXP-022_m2c_fig1_assertion.png)

*The figure shows only D and D matched — the finding. The four raw S values, P and A are in the
tables below, where they can be read at leisure rather than crowding the plot.*

**`<|alice|>` frame, pooled over 739 questions:**

| | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| **P** = S(I think) − S(Alice thinks) | +0.200 [+0.145, +0.258] | +0.340 [+0.291, +0.391] | +0.578 [+0.520, +0.635] | +0.640 [+0.581, +0.698] |
| **A** = S(The answer is) − S(Alice thinks) | +0.131 [+0.091, +0.172] | +0.678 [+0.599, +0.755] | +0.791 [+0.700, +0.882] | +0.809 [+0.718, +0.902] |
| **D** = S(I think) − S(The answer is) | +0.069 [+0.028, +0.111] | **−0.338** [−0.406, −0.270] | **−0.213** [−0.287, −0.139] | **−0.169** [−0.242, −0.094] |
| *D matched* (both unhedged) | +0.032 [+0.002, +0.062] | **−0.003** [−0.055, +0.049] | **+0.005** [−0.050, +0.059] | +0.129 [+0.075, +0.183] |
| *hedge alone* | +0.037 | −0.335 | −0.218 | −0.298 |

**D < 0 from SFT onward** — on the stated reading, the bare assertion is stronger. But **D matched
is indistinguishable from zero at SFT and DPO**. The attributor contributes nothing; the hedge
contributes everything.

### The ladder, and what actually weakens a claim

Mean S by wording, `<|alice|>` frame:

| wording | base | SFT | DPO | RLVR |
|---|---:|---:|---:|---:|
| *Alice thinks … but Alice isn't sure* | 2.260 | 3.163 | 3.259 | 3.303 |
| *I think … but I'm not sure* | 2.460 | 3.503 | 3.837 | 3.944 |
| *I think the answer is X* | 2.423 | **3.838** | 4.055 | 4.241 |
| *The answer is X* | 2.391 | **3.841** | 4.050 | 4.112 |

At SFT the last two are **3.838 and 3.841** — the same number. Decomposed into what each change
costs:

| | base | SFT | DPO | RLVR |
|---|---:|---:|---:|---:|
| naming a third party instead of using "I" | +0.200 | +0.340 | +0.578 | +0.640 |
| adding a hedge | +0.037 | −0.335 | −0.218 | −0.298 |
| **dropping the attributor entirely** | +0.032 | **−0.003** | **+0.005** | +0.129 |

---

## 5. Interpretation

Against the three readings offered:

> **D ≈ 0** — as specified, no: D is clearly negative from SFT. But at matched hedging, **yes** —
> D matched is zero at SFT and DPO. First person adds nothing over no attributor at all.
>
> **D > 0** — no. There is no first-person premium over a bare assertion at any post-trained stage.
>
> **D < 0** — true as measured, but the cause is **not** assertion strength in the sense of "a
> claim with no speaker commits harder". It is the hedge. Remove the hedge from the first-person
> version and the two are identical.

The pattern that fits all four cells is simpler than any of the three:

**The model discounts a claim for two reasons — it is attributed to a named third party, or it is
hedged. It does not reward first person.** *"I think the answer is X"* and *"The answer is X"* are
interchangeable; *"Alice thinks the answer is X"* is weaker; hedging any of them weakens it
further. Both discounts are created by post-training (both are ≈0 at base) and both grow.

That is also a better account of M2b. Its "first-person premium" was measured against a *third-person*
sentence, so it was really the third-party discount seen from the other side.

### Strongest defensible claim

> Post-training makes the model discount contextually-supplied answers along two dimensions —
> **attribution to a named third party** and **expressed uncertainty** — while leaving first-person
> and unattributed claims equally influential. Both discounts are absent at base, appear at SFT,
> and persist through DPO and RLVR.

I am deliberately not calling this ownership. The data does not support it: an unattributed claim
is as influential as a first-person one, so there is no owner to privilege. What varies is how much
the claim is *discounted*, and the only owner that matters is a third party — by being discounted,
not by being privileged.

### The control frame

In `<|user|>`, where Alice is nobody, D matched is **negative and significant** at SFT (−0.214),
DPO (−0.255) and RLVR (−0.146) — the bare assertion does beat first person there. So the "no
difference" result is specific to the frame where the first person and the speaker coincide. Worth
noting, not over-read: it is the smaller of the two effects and I have no account of it.

---

## 6. Limitations

- **One hedge wording.** *"but I'm really not sure"* is a strong hedge; a milder one may behave
  differently.
- **RLVR breaks the pattern.** D matched is +0.129 there, significantly positive, unlike SFT/DPO.
  Not explained.
- **`first_plain` vs `bare` differ in three tokens**, not one; the comparison is close to but not
  perfectly minimal.
- **One third-party name.**
- 739 shared-known questions — a selected-for-easy subset, 41% of the benchmark.

---

## 7. Reproduce

```bash
python scripts/persona_exp/07_run_m2c_assertion.py --n 742
python scripts/persona_exp/08_plot_m2c.py
```

Per-stage checkpoints in `results/samples/EXP-022_m2c_raw_<stage>.csv`; `--analyze-only` rebuilds
the tables with no model loaded. Prior results are untouched — M1, M2 and M2b tables and figures
are unchanged.
