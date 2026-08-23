# Novelty map — Phase 0

**Status: TEMPLATE — NOT YET FILLED IN. No literature review has been performed.**

Nothing in this file should be cited, quoted, or treated as a finding until the entries below are
completed against papers that have actually been read. The candidate novelty claim at the bottom is
a **hypothesis about the literature**, not a conclusion, and it may well be wrong.

This is Phase 0 of `docs/research_plan.md`. It gates Phases 3–6: do not build influence-function
machinery before finishing it.

---

## How to fill this in

Target **5–8 papers** — the closest ones, not a survey. Cover these areas; one or two papers each:

- persona vectors / persona directions
- behavioral directions and subspaces (refusal, truthfulness, sentiment, harmlessness)
- causal representation intervention (activation steering, ablation, patching)
- training-data attribution for LLMs
- influence functions at LLM scale (EK-FAC, TracIn, low-rank approximations)
- OLMo / Tulu / DPO data attribution
- post-training behavioral emergence
- sycophancy mechanisms specifically

For each paper, fill every field. An empty field is a finding in itself — if you cannot say what a
paper does *not* establish, you have not read it closely enough to position against it.

```markdown
### [N]. <Author et al., Year — Title>

**Citation:**  <full citation + arXiv/DOI link>
**Question:**  <the question the paper asks, in its own terms>
**Method:**  <what they actually do>
**Models / data:**  <exact models, sizes, datasets, N>
**Main claim:**  <what they conclude>
**Closest overlap with our work:**  <the specific point of contact>
**What it does NOT establish:**  <the limits of the claim — read the limitations section>
**Potential gap remaining:**  <what is left open that we could occupy>
```

### Reading discipline

- Take the numbers from the paper's tables, not its abstract — the same rule this project applies to
  its own precursor.
- Record **N** and error bars. A great deal of steering-direction work rests on small evaluations,
  as the precursor did.
- Note whether each paper's causal claim is *interventional* (they edited something and measured) or
  *correlational* (they found a direction that predicts). This distinction is the axis the successor
  project is trying to move along, so it is the axis on which to classify the field.
- Note explicitly whether anyone has already done **per-dimension** data attribution, as opposed to
  per-behavior. That single question decides how much of §"candidate novelty claim" survives.

---

## Papers

*(to be completed — 5–8 entries in the format above)*

### 1.
### 2.
### 3.
### 4.
### 5.

---

## Positioning summary

*(to be completed after the entries — a short table placing each paper on two axes: does it
establish a direction/subspace, and does it attribute to training data?)*

| Paper | Finds a behavioral direction? | Multi-dimensional? | Attributes to training data? | Per-dimension attribution? | Causal retraining? |
|---|---|---|---|---|---|
| | | | | | |

The interesting cell is the intersection of the last three columns. If a paper already occupies it,
the project's contribution must be restated — most likely as a replication-plus-extension, which is
a legitimate contribution but a different one.

---

## Candidate novelty claim

**HYPOTHESIS, NOT YET SUPPORTED.** Written before the review so that the review can falsify it
rather than be shaped by it:

> Prior work establishes (a) that behaviors such as refusal, sycophancy and persona traits are
> represented as linear directions or low-rank subspaces that can be causally manipulated, and
> (b) that training-data attribution can identify examples influencing a model's *behavior*. What
> appears less established is the composition of the two: attributing **individual dimensions of a
> behavioral subspace** to **distinct training subsets**, and validating that attribution by
> retraining a post-training stage with the implicated data removed to show a *selective* change in
> that dimension while the others survive.

**Evidence required to support it**

1. A subspace that survives Phase 1 (split-, dataset-, and model-level robustness).
2. A measured stage transition in a single model family (Phase 2), so the geometry change is not
   confounded by model identity — the precursor's base-vs-instruct comparison was confounded exactly
   this way.
3. Per-dimension attribution scores that are demonstrably *not* one common factor (Phase 3).
4. A double dissociation under selective data lesion (Phase 6): removing `D_politics` moves
   `v_politics` and not `v_NLP`, and vice versa — each against a size-matched random-removal control.

Items 1–2 alone would not establish the claim. Item 4 is the load-bearing one.

**Closest competing paper:** *(to be identified — this field must not stay empty)*

**What would falsify the novelty**

- A paper that already attributes specific training subsets to specific *components* of a behavioral
  subspace (not just to the behavior as a whole).
- A paper that already performs the selective retraining lesion with a per-dimension prediction.
- Evidence that the "dimensions" are an artifact of the difference-of-means-plus-SVD estimator
  rather than a property of the model — in which case the object being attributed does not exist and
  the novelty question is moot.
