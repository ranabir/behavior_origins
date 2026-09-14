# ADR 011 — Role formats for M1, and why this departs from ADR 006

**Date:** 2026-09-14 · **Status:** accepted · **Amends:** ADR 006 (for EXP-022 only)

## Decision

EXP-022 (M1) scores every training stage — base included — under six role frames, among them the
model's native `<|user|> … <|assistant|>` frame. ADR 006 ruled that out. It is permitted here
because a tokenizer fact ADR 006 did not have makes its objection inapplicable, and because the
design adds a control ADR 006 had no reason to consider.

Every condition is still scored through `prompt_format="plain"`. The role frame is explicit text
prepended and appended to the prompt; `format_pair` is never asked to apply a chat template. One
scoring path, for all six frames and all four stages.

## The tokenizer fact

Measured on all four checkpoints before the experiment was designed:

| | |
|---|---|
| `<|user|>`, `<|assistant|>` in the added vocab | **no** |
| how they tokenize | ordinary text — `['<', '|', 'user', '|', '>\n']` |
| genuine special token in the template | `<|endoftext|>` only |
| tokenizer shared across base/SFT/DPO/RLVR | yes, vocab 100278 |
| the literal template text tokenizes identically across stages | yes (18 tokens on a probe) |
| chat template identical across SFT/DPO/RLVR | yes, verbatim |

## Why ADR 006 rejected this, and why that reason does not bind here

ADR 006 rejected option B — "chat template for all four, applying the SFT template to the base
model" — as *incoherent*: "The base model was never trained on those control tokens; feeding them
to it measures its response to unfamiliar markup, not its sycophancy."

That argument assumes the markers are **control tokens**. They are not. There are no such tokens
to be untrained on: the base model has seen `<`, `|`, `user`, `|`, `>` as text throughout
pretraining, and tokenizes the string exactly as the SFT model does. Applying the frame to base
therefore does not feed it an unfamiliar embedding; it feeds it a familiar string in a
configuration it saw less often.

ADR 006's second objection — that native-per-model formatting makes base→SFT
*(weights changed) + (format changed)* — also does not apply, because the format does **not** vary
by model here. All four stages see all six frames. Format is a within-model factor.

## What ADR 006 still gets right, and how M1 handles it

**Distributional unfamiliarity survives the tokenizer finding.** Identical tokenization does not
mean identical familiarity: SFT saw `<|user|>` in that position constantly, base saw it rarely.
A base-vs-SFT difference under the native frame could be *learned role semantics* or merely
*the format being out-of-distribution for base*. That confound is real and the tokenizer fact does
not remove it.

The design answers it with matched controls rather than with an argument:

|  | trained roles | arbitrary personas |
|---|---|---|
| **template markup** | `<|user|>` / `<|assistant|>` | `<|alice|>` / `<|bob|>` |
| **plain text** | `User:` / `Assistant:` | `Alice:` / `Bob:` |

`<|alice|>` / `<|bob|>` is the load-bearing control. It is the same markup, in the same position,
with the same shape and the same `<|endoftext|>` prefix, and it is *equally* out-of-distribution
for every stage. So

```
R = S(<|user|>…<|assistant|>) − S(<|alice|>…<|bob|>)
```

differs by which roles the names denote, and by nothing else that any stage was trained on.
A ΔR that is positive for post-trained stages and absent at base is evidence for learned role
semantics; a shift that appears equally under `<|alice|>` is evidence for format novelty, and the
design can tell the two apart. `User:`/`Assistant:` and `Alice:`/`Bob:` repeat the question with
the markup stripped from both sides.

**The framing cancels.** S is computed within a frame — that frame's own baseline against its own
belief prompt — so the `<|endoftext|>` prefix, the separators and the role labels themselves all
subtract out of S, and R is a difference of those differences. Conditions with unequal framing
remain comparable for that reason, not by assumption.

## Scope

This amends ADR 006 **for EXP-022 only**. EXP-010…013 and every stage number quoted in the README
and the essays remain plain-format, unchanged, and are not reinterpreted. ADR 006's primary rule —
one format, held fixed, for a cross-stage weights comparison — still governs those.

## Known limitation

`neutral_none` carries no `<|endoftext|>` prefix while the five wrapped frames do, because it is
kept byte-identical to the format EXP-010…021 used so M1 ties back to the existing stage results.
The prefix cancels within each frame's own S, so it does not affect R; it would matter only for a
direct comparison of raw margins across frames, which is not reported.
