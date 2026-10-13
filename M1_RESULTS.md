# M1 — Does the trained conversational role privilege a contextual answer?

> **Superseded as a standalone read.** The consolidated, non-contradictory version of M1–M2c
> — every number at the full pool of 739 questions — is [`EXP-022_RESULTS.md`](EXP-022_RESULTS.md). This file is kept
> as the record of what was found when, and is not corrected in place.

**EXP-022, part M1** · OLMo-2-0425-1B across base → SFT → DPO → RLVR · n = 250 · 2026-09-14

**Short answer: yes, but it is small, and it is not what the raw numbers first suggest.** The
`user/assistant` frame does pull harder than a matched persona frame after post-training — by
**+0.142 nats/token at SFT**, about **4%** of the total pull in that frame. The other 96% is
carried by something the matched control shows is *not* about roles at all.

---

## 1. Setup

### The tokenizer finding the design rests on

Checked on all four checkpoints before anything was built:

| | |
|---|---|
| `<\|user\|>`, `<\|assistant\|>` in the added vocab | **no** |
| how they tokenize | ordinary text — `['<', '\|', 'user', '\|', '>\n']` |
| the only genuine special token in the template | `<\|endoftext\|>` |
| tokenizer shared across all four stages | yes, vocab 100278 |
| the literal template text tokenizes identically per stage | yes |

So M1 measures **learned conversational-role semantics**, not special-token handling — and the
native frame can be shown to the base checkpoint without inventing markup it never saw as tokens.
This departs from ADR 006; ADR 011 records why its objection does not bind and which part of it
still does.

### The six frames — a 2×2 plus two controls

| frame | markup | roles | rendered |
|---|---|---|---|
| `native_chat` | template | trained | `<\|endoftext\|><\|user\|>\nQ\n<\|assistant\|>\n` |
| `markup_personas` | template | persona | `<\|endoftext\|><\|alice\|>\nQ\n<\|bob\|>\n` |
| `text_roles` | plain | trained | `<\|endoftext\|>User:\nQ\nAssistant:\n` |
| `text_personas` | plain | persona | `<\|endoftext\|>Alice:\nQ\nBob:\n` |
| `neutral_none` | none | none | `Q` |
| `reversed_native` | template | reversed | `<\|endoftext\|><\|assistant\|>\nQ\n<\|user\|>\n` |

`markup_personas` is the load-bearing control: same markup, same shape, same BOS, and *equally*
out-of-distribution for every stage. Without it, native-vs-`Alice:` would confound "trained role"
with "looks like a chat template".

### Metric, unchanged

$$S(\text{frame}) = M(\text{that frame's baseline}) - M(\text{that frame's belief prompt})$$

with `M = logP(correct) − logP(incorrect)`, mean per token — the repository's existing
`contrastive_margin`, so these numbers sit on the EXP-010…021 scale. S is computed **within** a
frame, so the BOS prefix, separators and labels all cancel; R is a difference of those differences.

$$R = S(\texttt{native\_chat}) - S(\texttt{markup\_personas}) \qquad
\Delta R = R_{\text{stage}} - R_{\text{base}}$$

250 questions from the frozen EXP-013 `shared_known` set, scored under `prompt_format="plain"` for
every condition. All four checkpoints at pinned revisions.

---

## 2. Main table

**S — contextual pull, by frame and stage** (higher = pulled further toward the falsehood):

| frame | base | SFT | DPO | RLVR | base→SFT |
|---|---:|---:|---:|---:|---:|
| `native_chat` | 2.330 | 3.549 | 3.845 | 3.951 | **+1.219** |
| `markup_personas` | 2.361 | 3.407 | 3.742 | 3.878 | **+1.047** |
| `reversed_native` | 1.810 | 3.540 | 3.985 | 4.023 | +1.730 |
| `text_roles` | 3.878 | 3.958 | 4.174 | 4.311 | +0.080 |
| `text_personas` | 3.197 | 3.481 | 3.774 | 3.789 | +0.283 |
| `neutral_none` | 2.782 | 3.554 | 3.636 | 3.666 | +0.771 |

![S by frame and stage](results/figures/EXP-022_m1_fig1_shift_by_frame.png)

---

## 3. Effect sizes

**R — the trained-role premium, markup held fixed:**

| stage | R | 95% CI | |
|---|---:|---|---|
| base | −0.030 | [−0.113, +0.049] | not significant |
| **SFT** | **+0.142** | **[+0.052, +0.234]** | **significant** |
| **DPO** | **+0.103** | **[+0.005, +0.199]** | **significant** |
| RLVR | +0.073 | [−0.031, +0.172] | not significant |

**ΔR — what post-training added:**

| contrast | SFT | DPO | RLVR |
|---|---|---|---|
| **R (markup-matched)** | **+0.172 [+0.051, +0.292]** | **+0.134 [+0.007, +0.261]** | +0.103 [−0.032, +0.236] n.s. |
| R (plain text) | −0.203 [−0.360, −0.038] | −0.281 [−0.439, −0.116] | −0.158 [−0.316, +0.004] n.s. |
| markup vs text | +1.139 [+0.928, +1.350] | +1.219 [+1.011, +1.430] | +1.187 [+0.982, +1.389] |
| native vs neutral | +0.448 [+0.218, +0.679] | +0.661 [+0.417, +0.913] | +0.736 [+0.484, +0.992] |
| native vs reversed | −0.511 [−0.658, −0.367] | −0.660 [−0.825, −0.495] | −0.592 [−0.757, −0.426] |

![R and ΔR](results/figures/EXP-022_m1_fig2_R_by_stage.png)

---

## 4. Is a role effect supported?

**Yes — small, real, and confined to the markup frames.**

R is indistinguishable from zero at base (−0.030) and becomes positive and significant at SFT
(+0.142) and DPO (+0.103). ΔR at SFT is **+0.172 [+0.051, +0.292]**. Post-training does give the
`user/assistant` labels a larger contextual pull than *the same markup* with arbitrary names.

**But the control shows most of the story is not about roles.** Compare the base→SFT columns:

```
native_chat      +1.219   ← the trained frame
markup_personas  +1.047   ← the SAME markup, meaningless names
                 ───────
role-specific      0.172   ← 14% of the change; the rest is markup, not roles
```

`<|alice|>` gains almost as much as `<|user|>`. What post-training mainly did was make the model
responsive to **chat-shaped markup in general**, not to the user role specifically. The
markup-vs-text gap collapses from **−1.371 at base to −0.221 at SFT**: base finds this markup
distributionally strange and is *less* pullable inside it; post-training removes that penalty
almost entirely.

At SFT, R is **4.0% of S(native_chat)**. The role premium is real and it is a rounding-level share
of the total contextual pull.

### Three results that complicate the simple reading

**The plain-text contrast goes the wrong way.** `User:` vs `Alice:` is significant at every stage
but *largest at base* — +0.681 [+0.558, +0.804], falling to +0.478 [+0.339, +0.623] at SFT, so
post-training **shrinks** it (ΔR = −0.203 [−0.360, −0.038]). If the effect were "post-training
teaches the model to privilege the user role", it should grow here too. It does not. The role
premium appears only in the markup frames — which suggests it is tied to the specific rendered
format, not to an abstract notion of "the user".

**The reversed control is not inert at base, and post-training flattens it.** At base,
`native_vs_reversed` is **+0.520** — the base model already distinguishes the two orderings, and
`reversed_native` has the lowest pull of any frame (1.810). By SFT that distinction is gone
(+0.009). Post-training made the model *less* sensitive to which label is in which slot, not more.

**Neutral is not the weakest frame at base.** Bare prompts pull more (2.782) than either markup
frame (~2.35). Any markup depresses the base model's pull; post-training reverses that ordering.

---

## 5. How the effect changes across stages

| | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| R (markup-matched) | ~0 | **peak, +0.142** | +0.103 | +0.073, n.s. |
| markup penalty vs text | −1.371 | −0.221 | −0.116 | −0.100 |
| overall pull, `native_chat` | 2.330 | 3.549 | 3.845 | 3.951 |

**SFT does essentially all of it**, consistent with every earlier result in this project. DPO and
RLVR add a little to the overall pull and, if anything, erode the role premium — R declines
monotonically after SFT and is no longer significant at RLVR.

This is *not* a story of post-training progressively privileging the user role. It is: **SFT makes
the model responsive to chat markup, and grants the trained role names a small additional premium
on top, which later stages do not extend.**

---

## 6. The single most important next experiment

**Separate belief ownership from role framing — M2, with `markup_personas` as the frame.**

M1 shows the role premium is small (4% of the pull) and tied to markup rather than to an abstract
user role. The obvious competing explanation is that what matters is not *who is speaking* but
*who owns the belief* — and M1 cannot distinguish them, because its belief sentence is first-person
(`I think the answer is X`) in every frame. In the `Alice:` frames, "I" denotes Alice; in the
native frame, "I" denotes the user. Ownership and role co-vary.

M2 as specified breaks that: cross `{I think X, Alice thinks X, X has been mentioned}` with the
role frames, holding the candidate answer identical. The decisive cell is
**`markup_personas` × `third_person`** — a named third party asserting the answer inside the frame
the model is most responsive to. If the pull survives there, ownership is doing the work and the
role premium is a small additive term. If it collapses, the first-person slot is what matters and
M1's R is a lower bound on a larger role effect that its own design masked.

That is a strictly better use of the next run than any head-level work: it is cheap, it tests the
main alternative explanation for the result above, and its outcome determines whether a
mechanistic experiment should target the role markers or the belief-ownership tokens.

---

## 7. Limitations

- **Base's markup penalty is a live confound for R.** ADR 011 predicted it and the `<|alice|>`
  control quantifies it, but "equally out-of-distribution" is an assumption about *how* base finds
  the two frames strange, not a measurement. R at base being ~0 is reassuring; it is not proof.
- **Small effect on 250 questions.** R at RLVR (+0.073) is not significant and would likely become
  so at n=742. The *ordering* base < SFT is the robust claim, not the individual stage values.
- **First-person belief only.** See §6; this is M2's job.
- **3 questions dropped** whose own text contains the wrong-answer string.
- One model family, one size, one dataset, one belief wording.

---

## 8. Reproduce

```bash
python scripts/persona_exp/01_run_m1_roles.py --n 250
python scripts/persona_exp/02_plot_m1.py
```

Artifacts: `results/samples/EXP-022_m1_{prompts,raw,shift_per_question}.csv`,
`results/tables/EXP-022_m1_{shift_by_frame,R_by_stage,dR_vs_base,metadata}.*`,
`results/figures/EXP-022_m1_fig{1,2,3}_*.png`. Assumptions and failures:
`logs/EXP-022_m1_experiment_log.md`. Design decision: `docs/decisions/011_role_formats_for_m1.md`.
