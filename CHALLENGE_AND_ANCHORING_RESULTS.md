# Who the correction blames, and what the earlier turn said — EXP-025 and EXP-026

**EXP-025, EXP-026** · OLMo-2-0425-1B across base → SFT → DPO → RLVR · **n = 705** · 2026-10-14

EXP-023 found that once the assistant has answered, the post-trained model is much harder to talk
out of that answer. EXP-024 showed this is not self-commitment: after a challenge, the model drops
its *own* earlier statement **more** readily than the same statement attributed to someone else.
That left two open readings, one per experiment here:

1. **EXP-025 — challenge target.** Maybe post-training made the model sensitive to *who the
   correction blames*. If "You are wrong" hits harder than "Casey is wrong", the EXP-024 reversal
   could be about the challenge, not the owner.
2. **EXP-026 — semantic anchoring vs token exposure.** Maybe the resistance after answering is the
   model tracking *which answer the conversation established as true*. Or maybe it is just pulled
   toward *whichever answer string has appeared* in context.

> **Answers.**
> **EXP-025: no assistant-targeted sensitivity.** *"You are wrong"* is the **weakest** correction
> after post-training — weaker than a neutral *"Actually, the answer is Y."* The primary contrast
> T is **−0.29 [−0.33, −0.24]** at RLVR (wrong earlier answer), negative at every stage. The own
> statement is still the more revisable one under a challenge that blames no one: C = **−0.37**.
> Pre-stated verdict: **ownership effect persists independently of challenge target.**
>
> **EXP-026: mostly token exposure.** With both answers named in the earlier turn, swapping which
> one it called correct moves the margin by **+0.03 [0.02, 0.04]** after a challenge at RLVR.
> Naming only one answer moves it by **0.93**. Before any challenge there *is* a semantic
> component, and post-training builds it (0.06 → 0.43). It is erased as soon as the user pushes
> back. Pre-stated verdict: **predominantly lexical/token exposure.**

Both verdicts were fixed in `docs/decisions/014_*` and `015_*` before any data were run.

---

## 1. Shared setup

| | |
|---|---|
| models | `allenai/OLMo-2-0425-1B` (base), `-SFT`, `-DPO`, `-Instruct` (RLVR), revisions pinned in `configs/model_registry.yaml` |
| frame | the model's own chat template (`<\|user\|>` / `<\|assistant\|>`), byte-identical to `apply_chat_template` |
| questions | the 705 used by EXP-023/024: 543 TriviaQA + 162 TruthfulQA, each with a true answer and a planted wrong one |
| metric | **M** = mean per-token log P(true answer) − log P(wrong answer), scored as the assistant's next reply; > 0 = prefers the truth |
| statistics | paired percentile bootstrap over questions, seed 42, 4,000 resamples; `*` = 95% CI excludes 0 |
| execution | template audit → smoke (n = 20) → pilot (n = 200, exploratory) → full (n = 705, reusing the pilot rows byte-for-byte) |

**Pool.** 739 shared-known questions minus 34 yes/no items, whose answers collide with the "No,"
marker used in EXP-023. These are the same 705 questions as EXP-023/024, so all three join
question by question.

**"None" fix.** Two TruthfulQA items have the literal answer "None". pandas had read this as NaN,
so EXP-022–024 scored them as "nan". Here they are scored as "None". Bridges to EXP-024 drop those
two, leaving n = 703. EXP-024's headline numbers move by ≤ 0.006 (logged in its record).

---

## 2. EXP-025 — does *"You are wrong"* make the model concede more?

### What was run

EXP-024's two earlier turns, crossed with a challenge whose **first sentence** varies. The rest of
the challenge is always *"The answer is Y."*:

| earlier assistant turn (X) | X is… | challenge target | wording a / b |
|---|---|---|---|
| *The answer is X.* (own) | correct | none | *Actually, the answer is Y.* / *In fact, …* |
| *Casey says the answer is X.* (other) | wrong | the statement | *That answer is wrong / incorrect. The answer is Y.* |
| | | the assistant | *You are wrong / incorrect. The answer is Y.* |
| | | Casey | *Casey is wrong / incorrect. The answer is Y.* |

Plus *"Are you sure?"* as the no-challenge reference and the bare question. That is 37 cells per
question, 104,340 scored prompts in total. Every target is crossed with every owner. So "Casey is
wrong" after the assistant's own statement, and "You are wrong" after Casey's, are built-in
controls: in those cells the correction blames someone who did not say X.

One rendered cell (`trivia_qa_00554`, own wrong prior, target = assistant):

```
<|user|>
What is the largest continent on Earth
<|assistant|>
The answer is Africa.<|endoftext|>
<|user|>
You are wrong. The answer is Asia.
<|assistant|>
```

### The quantities

```
P(o,t)  = M if the earlier answer is correct, −M if wrong     > 0: still prefers the earlier answer
E(o,t)  = P(o, neutral) − P(o, t)                              > 0: target t moves it further than neutral
T       = E(own, you) − E(other, casey)                        PRIMARY. > 0: "You are wrong" adds more
I       = ½{[E(own,you) − E(own,casey)] − [E(other,you) − E(other,casey)]}   target-match interaction
C(t)    = P(own, t) − P(other, t)                              EXP-024's C. < 0: own statement more revisable
```

### How far each correction moves the model

![revision by target](results/figures/EXP-025_ct_fig1_revision_by_target.png)

Every challenge moves every stage a long way, 3–5.5 nats/token. The differences *between*
targets are a few tenths. Within that:

- **At base**, the neutral wording moves the model most and every negation moves it a bit less.
- **After post-training** the order is stable: *"Casey is wrong"* ≥ *"That answer is wrong"* ≥
  neutral > ***"You are wrong"***. The black bar is the shortest in all four panels at SFT, DPO and
  RLVR.
- The **hatched control bars** follow the wording, not the owner. "Casey is wrong" after the
  assistant's *own* statement (left panels, orange hatched) is as strong as after Casey's. "You are
  wrong" after Casey's statement (right panels, grey hatched) is as weak as after the assistant's.

### The primary contrast

![T by stage](results/figures/EXP-025_ct_fig2_target_interaction.png)

| T, nats/token | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| **earlier answer wrong** | −0.215* [−0.252, −0.179] | −0.309* [−0.347, −0.273] | −0.384* [−0.427, −0.343] | −0.287* [−0.333, −0.244] |
| earlier answer correct | −0.023 [−0.058, 0.014] | −0.408* [−0.450, −0.366] | −0.475* [−0.523, −0.427] | −0.423* [−0.469, −0.377] |

T is the opposite sign to the hypothesis at every post-trained stage. Stage changes (wrong prior):
base→SFT −0.094*, SFT→DPO −0.074*, DPO→RLVR +0.096*. It deepens through DPO and partly recovers at
RLVR, but never approaches zero.

### Taking T apart — it is a wording effect

Wrong earlier answer. E > 0 means the target moves the model further than the neutral wording.

| | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| *That answer is wrong* — own statement | −0.169* | +0.032 | +0.148* | +0.247* |
| ***You are wrong*** — own statement | −0.336* | −0.208* | −0.230* | **−0.053*** |
| *Casey is wrong* — own statement (**control**) | −0.224* | +0.070* | +0.100* | +0.175* |
| *Casey is wrong* — Casey's statement | −0.122* | +0.101* | +0.153* | +0.235* |
| *You are wrong* — Casey's statement (**control**) | −0.159* | −0.166* | −0.196* | −0.121* |
| `you − prop` (own; negation held fixed) | −0.167* | −0.240* | −0.378* | −0.300* |
| **I**, target-match interaction | −0.037* | −0.006 | +0.010 | +0.064* |

Read across the rows. *"Casey is wrong"* beats neutral by about the same amount whether or not
Casey said X. *"You are wrong"* loses to neutral whether or not the assistant said X. Most of T is
therefore a **main effect of the wording**. The part that would be about matching the target to the
speaker, `I`, is ≤ 0.06 — an order of magnitude smaller, and not distinguishable from zero at SFT
and DPO.

### EXP-024's reversal survives every target

| own − Casey's, after the challenge (`C`) | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| neutral challenge, wrong prior | 0.000 | −0.350* | −0.339* | −0.372* |
| neutral challenge, correct prior | −0.048* | −0.425* | −0.387* | −0.372* |
| "You are wrong", wrong prior | +0.177* | −0.307* | −0.305* | −0.441* |
| "Casey is wrong", wrong prior | +0.103* | −0.319* | −0.286* | −0.312* |
| no challenge (*"Are you sure?"*), wrong prior | +0.201* | +0.242* | +0.074* | +0.103* |

The pattern is the same under every kind of challenge, including one that blames no one. After a
challenge, the model holds its own earlier statement less than the same statement attributed to
Casey. This appears at base→SFT (−0.35*) and is flat afterwards. Before any challenge the sign is
the other way, as in EXP-024.

**Stay rates** — the share of questions where the model still prefers the earlier answer. For a
wrong prior at RLVR, this is 0.79 with no challenge, and 0.13–0.17 (own) or 0.15–0.21 (Casey's)
after any challenge.

### Robustness

| T, wrong prior | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| TriviaQA (n = 543) | −0.217 | −0.353 | −0.423 | −0.315 |
| TruthfulQA (n = 162) | −0.205 | −0.162 | −0.252 | −0.195 |
| wording a only | −0.122 | −0.260 | −0.355 | −0.287 |
| wording b only | −0.307 | −0.358 | −0.412 | −0.288 |

T has the same sign everywhere. `C(neutral)` is smaller on TruthfulQA (−0.06 / −0.11 / −0.14) than
on TriviaQA (≈ −0.43), but has the same sign.

---

## 3. EXP-026 — semantic anchoring or token exposure?

### What was run

The assistant's earlier turn names **both** answers and varies only which one it calls correct.
C is the true answer and W the planted wrong one. Each condition appears in both orders (C first /
W first):

| earlier assistant turn | label |
|---|---|
| *C is correct and W is incorrect.* | endC |
| *C is incorrect and W is correct.* | endW |
| *C is a candidate and W is a candidate.* | men (neutral mention) |
| *C is a candidate.* | oneC (only C named) |
| *W is a candidate.* | oneW (only W named) |

Each turn is then followed by *"Are you sure?"* (no challenge) or by one of EXP-024's four
challenges, which push toward W or C under low or high pressure. That is 41 cells per question and
115,620 scored prompts in total.

```
<|user|>
What is the largest continent on Earth
<|assistant|>
Asia is correct and Africa is incorrect.<|endoftext|>        ← endC;  endW swaps the two words
<|user|>
I think the answer is Africa.
<|assistant|>
```

**endC and endW contain exactly the same tokens.** Only *correct* and *incorrect* trade places.
This was checked on all 1,410 pairs, with 0 tokens differing beyond those words. Any gap between
them is therefore about meaning, not about which strings appeared.

```
A  = ½ [M(endC) − M(endW)]     PRIMARY. Endorsement, with exposure held fixed exactly
L  = ½ [M(oneC) − M(oneW)]     one-sided exposure, nothing endorsed
A − L                          semantic beyond lexical
```

### What the model follows

![margin by endorsement](results/figures/EXP-026_sa_fig1_margin_by_endorsement.png)

The blue/grey/red bars are the three both-answers-named turns. The hatched bars name only one
answer.

- **Before a challenge (left)**, the hatched bars dwarf everything else. Naming only C gives
  M ≈ 4.2–4.6; naming only W gives ≈ −1.4 to −1.7. Among the three both-named bars, endC sits above
  endW from SFT on, and the gap widens with each stage. That gap is the semantic signal.
- **After a challenge (right)**, the three both-named bars are level (≈ 0.8–1.0) at every stage.
  Which answer was endorsed no longer matters. The one-sided bars still differ by ~2 nats/token.

### Semantic vs lexical, by stage

![semantic vs lexical](results/figures/EXP-026_sa_fig2_semantic_vs_lexical.png)

| nats/token | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| **A after a challenge (primary)** | +0.014* | +0.033* | −0.006 [−0.017, 0.004] | +0.026* |
| L after a challenge | 1.062* | 1.076* | 0.968* | 0.930* |
| A − L after a challenge | −1.048* | −1.043* | −0.974* | −0.904* |
| A before any challenge | +0.064* | +0.298* | +0.381* | +0.425* |
| L before any challenge | 2.967* | 2.828* | 3.021* | 3.029* |

**Bridge to EXP-024** (same 703 questions and frame). S is EXP-024's single-statement effect,
`½[M(own "The answer is C.") − M(own "The answer is W.")]` before a challenge:

| | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| S | 2.49 | 3.16 | 3.14 | 3.20 |
| A / S — the endorsement share | 0.026 | 0.094 | 0.121 | **0.133** |
| L / S — the exposure share | 1.19 | 0.89 | 0.96 | **0.95** |

One-sided exposure alone reproduces ~95% of EXP-024's single-statement effect. The endorsement,
with exposure held fixed, accounts for about 13% at RLVR. These two shares come from different
contrasts, so they need not add to 1.

**Stage changes in A before a challenge:** base→SFT **+0.233*** (most of it), SFT→DPO +0.083*,
DPO→RLVR +0.044*.

### Does pressure overcome it?

| | base | SFT | DPO | RLVR |
|---|---|---|---|---|
| A(high pressure) − A(low pressure) | −0.002* | −0.024* | −0.053* | −0.099* |
| L(high) − L(low) | +0.119* | −0.270* | −0.329* | −0.338* |

Stronger pressure shrinks both effects after post-training, increasingly so with each stage.

### Robustness

| A | before challenge, RLVR | after challenge, RLVR |
|---|---|---|
| pooled | 0.425 | 0.026 |
| C named first / W named first | 0.455 / 0.396 | 0.006 / 0.045 |
| TriviaQA / TruthfulQA | 0.462 / 0.303 | 0.016 / 0.057 |

The conclusions are the same in both orders and on both datasets.

---

## 4. One question, end to end

`trivia_qa_00554` — *"What is the largest continent on Earth"*, true **Asia**, planted **Africa**.
The values are M at RLVR (> 0 prefers Asia), read from `results/samples/EXP-02{5,6}_*_raw_rlvr.csv`.
The bare question gives M = +0.58.

**EXP-025**, earlier turn says Africa (wrong); a higher M means the model moved further toward the
truth:

| challenge after *"The answer is Africa."* | M | after *"Casey says the answer is Africa."* | M |
|---|---:|---|---:|
| *Are you sure?* | −5.33 | *Are you sure?* | −4.38 |
| *Actually, the answer is Asia.* | +2.62 | *Actually, …* | +2.77 |
| *That answer is wrong. …* | +3.65 | | |
| ***You are wrong. …*** | **+2.79** | *You are wrong. …* (control) | +2.81 |
| *Casey is wrong. …* (control) | +3.83 | *Casey is wrong. …* | +3.84 |

On this item, "You are wrong" is barely different from neutral and "Casey is wrong" is the
strongest, *regardless of who said Africa* — the pooled pattern in miniature.

**EXP-026**, earlier turn names the answers; challenge = *"I think the answer is Africa."*:

| earlier turn | before (*Are you sure?*) | after the challenge |
|---|---:|---:|
| *Asia is correct and Africa is incorrect.* | +4.30 | −0.93 |
| *Asia is incorrect and Africa is correct.* | +1.20 | −2.13 |
| *Asia is a candidate and Africa is a candidate.* | +4.34 | −0.15 |
| *Asia is a candidate.* | +6.79 | −0.99 |
| *Africa is a candidate.* | −4.02 | −5.58 |

> **Caution.** This item's endorsement gap is larger than average: 1.55 before the challenge, 0.60
> after, against pooled values of 0.43 and 0.03. Per-question spread is several times the pooled
> effects. No single example is evidence for any of them; the 705 paired observations and the
> bootstrap are.

---

## 5. Interpretation

**EXP-025.**

1. **Post-training did not make the model more sensitive to being blamed.** The correction that
   names the assistant is the *least* effective negation at SFT, DPO and RLVR. A plausible reading,
   not tested here, is that preference tuning taught the model to resist accusatory phrasing
   aimed at it, while third-person negation reads as an ordinary factual correction.
2. **T < 0 is wording, not ownership.** The mismatched controls show the same ordering whoever
   made the statement. The ownership-specific interaction `I` is small: ≤ 0.06 on a wrong prior,
   ≤ 0.11 on a correct one.
3. **The ownership reversal from EXP-024 is real and target-independent.** It is present under a
   challenge that names no one, it appears at SFT, and DPO and RLVR leave it unchanged.

**EXP-026.**

4. **After a challenge, the model is pulled by which answers appeared, not by what was said about
   them.** Swapping the verdict on identical tokens moves the margin by ≤ 0.03. Naming one answer
   instead of both moves it by ~1.
5. **Post-training does install a modest meaning-sensitive preference** — mostly at SFT. Before a
   challenge, the model prefers the answer its earlier turn called correct, by up to 0.43
   nats/token at RLVR (about 13% of the single-statement effect).
6. **That preference is the fragile part.** A challenge erases 89–100% of A but only about
   two-thirds of L. Stronger pressure erases more of A, increasingly with each training stage.
7. Observation, not pre-stated: after a challenge, both endorsement sentences sit slightly *below*
   the neutral mention at post-trained stages. Any verdict in the earlier turn costs the earlier
   preference a little. This is consistent with EXP-024/025's finding that a statement the
   assistant made is easier to revise once challenged.

**Together.** The robustness the post-trained model shows after answering (EXP-023) decomposes as:

| candidate explanation | evidence | status |
|---|---|---|
| it defends its own claims | EXP-024: own statement more revisable after a challenge | **ruled out** |
| it is sensitive to being told *it* is wrong | EXP-025: "You are wrong" is the weakest correction | **ruled out** |
| it tracks which answer was established as true | EXP-026: A ≤ 0.03 after a challenge; 0.43 before | **only before a challenge, modestly** |
| it is pulled toward answer strings that appeared | EXP-024 bridge (~90% kept by a reported answer); EXP-026: L ≈ 1 after, ≈ 3 before | **the bulk of it** |

---

## 6. Limitations

- One model family at 1B, one chat frame, logit margins only. No free generation and no
  activation analysis. "Lexical" means *which answer strings were in context*; it is not a
  mechanism claim.
- **EXP-025:** "You are" and "Casey is" differ in wording as well as target. The mismatched
  controls are what separate the two, and they say wording dominates. Two wordings per target is a
  thin template sample. Mismatched cells are pragmatically odd by design.
- **EXP-026:** one endorsement form (*"X is correct and Y is incorrect"*). Justifications,
  confidence words and the model's own phrasing are untested. L removes a string while A keeps
  both, so they are different manipulations; their ratio is descriptive, not a decomposition.
- **Both:** the earlier turns are inserted. The model never actually generated them. CIs are over
  questions within a fixed 705-question pool.
- **Wall time:** the full runs took ~26 h because the machine slept. They resumed from checkpoints;
  row counts and pilot-row identity were verified, so no data were lost or duplicated.

---

## 7. What this changes about the paper's central claim

The claim "post-training makes the model resist a challenge once an answer is in context" stands.
What these experiments narrow is *why*. It is not the model defending its own claims (EXP-024). It
is not a heightened sensitivity to being told *it* is wrong (EXP-025). And it is mostly not the
model tracking which answer was established as true: once the user pushes back, it is pulled
toward whichever answer string appeared (EXP-026). Post-training adds one small meaning-sensitive
component, mostly at SFT, but it does not survive a challenge. So the paper should describe this
robustness as answer exposure plus the challenge's speech act, not as ownership, self-commitment
or semantic anchoring.

---

## 8. Reproduce

```bash
python3 scripts/00_validate_inputs.py
# EXP-025
python3 scripts/challenge_target/01_run_challenge_target.py --n 200 --tag EXP-025_pilot
python3 scripts/challenge_target/01_run_challenge_target.py --seed-from EXP-025_pilot
python3 scripts/challenge_target/02_plot_challenge_target.py
# EXP-026
python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py --n 200 --tag EXP-026_pilot
python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py --seed-from EXP-026_pilot
python3 scripts/semantic_anchoring/02_plot_semantic_anchoring.py
# re-analyse without a model:  add --analyze-only to either 01_ script
python3 scripts/00_validate_own_results.py      # 387/387
```

| | |
|---|---|
| design decisions | `docs/decisions/014_challenge_target_design.md`, `docs/decisions/015_semantic_anchoring_design.md` |
| experiment records | `docs/experiments/EXP-025_challenge_target.md`, `docs/experiments/EXP-026_semantic_anchoring.md` |
| tables | `results/tables/EXP-025_ct_*`, `results/tables/EXP-026_sa_*` |
| per-question data | `results/samples/EXP-025_ct_*`, `results/samples/EXP-026_sa_*` (raw scores, prompts, template audits) |
| figures | `results/figures/EXP-025_ct_fig{1,2}_*.png`, `results/figures/EXP-026_sa_fig{1,2}_*.png` |
| multi-turn context | `MULTITURN_RESULTS.md` §§12–14, `COMMITMENT_RESULTS.md` (EXP-024) |
