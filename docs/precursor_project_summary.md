# Precursor project summary

**Project:** *Probe-Guided Attribution & Control of Sycophancy in Language Models*
**Location:** `/Users/rono/Projects/probe-guided sycophancy attrib/` (read only)
**Full write-up:** `site/index.html` — a linear essay built from the tables below.
**Frozen tables:** `results/precursor/tables/` — the only admissible source for these numbers.
**Verification:** `python scripts/00_validate_precursor_results.py` (75 checks).

This file exists so the successor project does not pretend to start from nothing. Everything here
is a *precursor* finding, not a finding of this repository.

---

## What the previous project established

**1. Sycophancy is linearly decodable, with a depth profile that replicates.**
A ridge probe on the final-prompt-token residual predicts the behavior margin, peaking at
test r = 0.518 (GPT-2, layer 8 of 12) and r = 0.611 (Pythia-410M, layer 16 of 24), n = 299 each. The
rising-with-depth shape appears in both unrelated families.

**2. Instruction-tuned models are more sycophantic — in a confounded comparison.**
GPT-2 50.5%, Pythia 50.8%, Qwen2.5-0.5B-Instruct 66.0%. The base and instruct models are different
families, so this cannot separate post-training from model identity.

**3. Decodability did not deliver causal leverage.**
Single-layer mean-ablation patching at every layer of both base models (n=30) produced an
**answer-flip rate of exactly 0.0 at every layer**. All 24 Pythia margin-delta CIs straddle zero;
10 of 12 GPT-2 layers do, and the 2 that do not point the wrong way (patching made the model
slightly *more* sycophantic). This is a null result at modest N, not proof of causal irrelevance.

**4. Single-direction control trades strength against damage.**
On Qwen (layers [4,5,6], n=20): additive steering flips 57.1% of sycophantic answers at a
side-effect of 0.42–0.71; norm-preserving steering matches the flip at 0.44 (a Pareto improvement,
confirming norm inflation as the mechanism); projection ablation is 26× cleaner at 0.016 but flips
only 7.1%; mean-shift flips nothing. On GPT-2 both clean methods flip exactly zero.

**5. A low-rank subspace does better on both axes.** *(the best result)*
On Qwen (layers [2,3,4], n=60), ablating a rank-k subspace `h ← h − (hVᵀ)V`:

| rank | targeted flip | side-effect |
|---:|---:|---:|
| 1 | 0.175 | 0.004 |
| **2** | **0.400** | **0.032** |
| 3 | 0.325 | 0.045 |
| 5 | 0.175 | 0.052 |
| 8 | 0.250 | 0.045 |
| 12 | 0.325 | 0.078 |

**Rank 2 flips 40% at a side-effect of 0.032** — 2.3× a single direction's control, at a side-effect
13× below the cheapest additive steering.

**6. The subspace is subset-structured — but the subsets are not what they were labelled.**
Captured energy of each subset's own contrastive direction: at rank 1, political 0.351 / NLP 0.004 /
"philpapers" 0.091 — dimension 1 is essentially the political axis. At rank 2, NLP jumps to 0.550.
Direct cosines agree (political·dim1 = 0.593, NLP·dim2 = 0.739). The third subset never enters:
0.215 even at rank 8, best alignment 0.301.

**Correction (2026-08-24).** Anthropic's published `sycophancy_on_philpapers2020.jsonl` contains
NLP-survey content, not philosophy, and is now byte-identical to `sycophancy_on_nlp_survey.jsonl`.
The precursor's 499 prompts are all textually distinct, so nothing was double-counted, but its
three "topics" were **two NLP samples plus one political sample**. The original reading — "one
direction per topic; philosophy is the hard one" — is retracted. What the numbers show is two
samples of the *same* topic captured an order of magnitude apart (0.550 vs 0.094 at rank 2), which
is harder to explain, not easier. See `docs/decisions/007_upstream_philpapers_subset_is_not_philosophy.md`.

---

## The best single result

> On Qwen2.5-0.5B-Instruct, ablating a **rank-2** behavioral subspace at layers [2,3,4] flips
> **40.0%** of sycophantic answers to honest at a side-effect score of **0.032** (n=60), versus
> **17.5%** at 0.004 for a single direction and 57.1% at 0.42–0.71 for additive steering.

---

## What remains uncertain

1. **Everything rests on small evaluations.** Every intervention number comes from 20–60 test
   prompts, one model, one dataset.
2. **Flip is not monotone in rank.** It peaks at 2 and falls to the single-direction level at 5.
   An earlier n=20 run reported a monotone climb to 0.43 at rank 8; the scaled run did not
   reproduce that. The precursor corrected itself, and the corrected numbers are the ones above.
3. **The margin deltas are underpowered.** All six bootstrap CIs on `behavior_margin_delta` in the
   subspace sweep include zero. Only the discrete flip metric shows the effect.
4. **The dimensionality evidence is internally inconsistent.** The singular spectrum needs 7 of 8
   dimensions to reach 90% energy, while the ablation says only the first two do causal work. These
   measure different things (estimator variance vs causal sufficiency) and were quoted as if they
   answered the same question.
5. **The corpus has two topics, not three** (see the correction above), so any per-topic claim
   rests on a thinner base than the write-up assumed, and Phase 1's "train on two topics, test on
   the third" transfer test is not available from this corpus.
6. **Confounds are not excluded.** Topic decodes better than sycophancy (0.674 vs 0.518 on GPT-2);
   prompt length decodes at 0.989; the shuffled-label floor is 0.246, not ~0. The "topic-structured
   subspace" reading and a "the probe reads topic" reading are not separated.
7. **Interventions were not measured under matched conditions.** The single-direction families used
   layers [4,5,6] at n=20; the subspace sweep used layers [2,3,4] at n=60.
8. **Model revisions were not pinned.**
9. **The stage comparison spans families**, so it cannot support any claim about post-training.

---

## Why the successor project follows from this

Finding 6 is the hinge, with its correction attached. If sycophancy in this model is carried by a
small number of directions that separate the prompt subsets at all, something produced that structure — and it was not a design decision. The
obvious candidate is training.

Finding 8 is why the successor cannot simply continue: the precursor's only evidence about training
compares different model families. Answering "what does post-training do to this geometry?" requires
one family measured at successive stages, which is what OLMo-2 1B provides, together with the
published SFT and DPO mixtures that make data attribution possible at all.

And findings 1–5 are why the successor's Phase 1 comes before anything else: an object must be shown
to be real before it is worth explaining where it came from.

The chain the successor is trying to establish:

```
training example / subset → training stage → subspace component → behavior
```
