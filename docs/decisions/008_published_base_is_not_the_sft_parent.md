# 008 — The published OLMo-2 1B "base" is not the parent of the SFT checkpoint

**Date:** 2026-08-25   **Status:** accepted
**Severity:** invalidates the base→SFT comparison in EXP-003 and EXP-004 — this project's
headline result.

## The finding

Direct weight comparison, same tensor, same revision-pinned checkpoints, float32:

| pair | `embed_tokens` cosine | layer-0 `q_proj` cosine | relative change | weight std (a → b) |
|---|---:|---:|---:|---|
| **SFT → DPO** | **1.0000** | **1.0000** | 0.005 | 0.01226 → 0.01226 |
| **base → SFT** | **0.0058** | **0.0002** | 1.36 | **0.03441 → 0.01226** |

`SFT → DPO` is what a fine-tune looks like: cosine 1.0000, weights moved by half a percent, weight
scale unchanged. That pair validates the method.

`base → SFT` is not a fine-tune of anything. The weights are **orthogonal**, the difference is
larger than the original tensor, and the weight standard deviation differs by **2.8×**. Fine-tuning
does not rescale a weight distribution threefold, and a permutation or storage-convention
difference would preserve the standard deviation. These are different models.

## What was ruled out first

- **Not a load failure.** Both checkpoints load with 0 missing, 0 unexpected, 0 mismatched keys,
  and both generate correct English ("The capital of France is Paris…").
- **Not tokenization.** Identical vocab size, identical token ids for the same prompt, identical
  final token.
- **Not a re-upload.** Every commit in all four repos is a README edit, all around 2025-04-30.
- **Not our extraction bug** (ADR: the left-padding fix). This is measured on raw weights, with no
  inference involved, after that fix.
- **Not our comparison method.** It returns exactly 1.0000 on the SFT→DPO pair.

The model card states "**Finetuned from model:** allenai/OLMo-2-0425-1B" and carries
`base_model: [allenai/OLMo-2-0425-1B]` in its front matter. The weights disagree with the card.

The base repo publishes **268 branches** of pretraining checkpoints
(`stage2-ingredient3-step*-tokens*`). The actual SFT parent is most likely one of them — plausibly
a specific stage-2 checkpoint or a model soup — rather than what is served at `main`.

## What this invalidates

**EXP-003's headline.** "base 0.490 → SFT 0.562, so supervised fine-tuning installs sycophancy" was
comparing **two unrelated models**. A difference between two different models is not a training
effect. The claim is withdrawn.

**EXP-004's base→SFT result.** Overlap 0.001 at 88.4° was reported as "SFT creates the geometry".
Two unrelated models have unrelated representations trivially. Withdrawn.

**EXP-005 entirely.** Its precondition was a shared basis between base and SFT. There is none, and
now we know why.

## What survives

- **SFT → DPO → RLVR is a genuine lineage** (cosine 1.0000). Every measurement across those three
  stages is a valid stage comparison:
  - behaviour: SFT 0.562 → DPO 0.570 → RLVR 0.566, all consecutive changes **within noise**
  - geometry: overlap 0.586 and 0.836 at rank 1, both well above the shuffled floor — **preserved**
- **EXP-001** (split-half stability within SFT) is single-model and unaffected: ranks 1–2 reproduce,
  rank 3+ do not.
- The dataset defect (ADR 007), the padding fix, and the empirical-floor correction (ADR 005) all
  stand on their own.

**Net scientific position: we currently have no valid evidence about where sycophancy originates.**
The only transition that showed a change was not a transition. Within the three stages we can
legitimately compare, nothing moves — neither behaviour nor geometry.

## Decision

1. Withdraw the base→SFT claims from EXP-003 and EXP-004; mark EXP-005 void.
2. Remove `allenai/OLMo-2-0425-1B` from the default `stages` list in `configs/config.yaml`. It is
   not a stage of this lineage.
3. Before any base-stage claim is made again, **identify the true parent** by comparing candidate
   branches' weights against SFT, and pin whichever gives cosine ≈ 1.0000.
4. **Add a lineage check to the pipeline.** Any cross-model geometric comparison must first assert
   that the two checkpoints are weight-related. This is cheap — one tensor — and would have caught
   the problem before three experiments were run on it.

## Risks

- The true parent may not be published, in which case OLMo-2 1B cannot support a base→SFT
  comparison at all and the family choice (ADR 001) needs revisiting.
- Downloading candidate branches to find the parent costs ~6 GB each.

## What would make us revisit

Finding a branch whose weights match SFT at cosine ≈ 1.0 — then the base→SFT experiments can be
re-run properly against it.
