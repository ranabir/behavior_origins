# 001 — Why OLMo-2 1B is the first stagewise model

**Date:** 2026-08-23   **Status:** accepted

## Decision
Phase 2 tracks the sycophancy subspace across the **OLMo-2 0425 1B** family:
`allenai/OLMo-2-0425-1B` → `-SFT` → `-DPO` → `-Instruct` (RLVR).

## Context
The precursor's headline stage claim — instruction-tuned models are more sycophantic (66% vs ~50%)
— compares **Qwen2.5-0.5B-Instruct against GPT-2 and Pythia**. Those differ in family, size,
pretraining corpus and tokenizer, so the comparison cannot separate "post-training causes
sycophancy" from "Qwen differs from GPT-2". Distinguishing H1 (pre-existing geometry) from H2
(training-created geometry) requires the *same model* at successive stages.

Requirements: public checkpoints at each stage of one model; small enough to run locally; and —
critically for Phases 3–6 — **published training data for each stage**.

## Alternatives considered

| Option | Why not |
|---|---|
| **Qwen2.5-0.5B base vs Instruct** | Same family and cheap, but only two points, no intermediate SFT/DPO checkpoints, and the training data is not public — Phases 3–6 would be impossible. |
| **OLMo-2 7B / 13B staged families** | Same virtues as the 1B; verified to exist. Rejected on cost: four checkpoints at 7B is ~56 GB and each activation-extraction pass is far slower on local hardware. Revisit if the 1B result is real and needs a scale check. |
| **Pythia intermediate pretraining checkpoints** | Excellent step granularity, but *pretraining* steps only — no SFT/DPO stages, and the interesting transition is hypothesized to be in post-training. |
| **Train our own SFT/DPO stages on a base model** | Maximum control, and eventually required for Phase 5 anyway. Rejected as a *starting* point: it front-loads a training pipeline before we know a transition exists to explain. |

## Why chosen
- **Verified, not assumed.** All four repos were confirmed against `huggingface.co/api` on
  2026-08-23; `config.json` reports 16 layers, hidden_size 2048, `Olmo2ForCausalLM`. The precursor's
  registry carried four `TODO_OLMO_*_ID` placeholders; this replaces them.
- **Four points, one family, one tokenizer** — the confound the precursor could not remove.
- **The training mixtures are public**: `allenai/tulu-3-sft-olmo-2-mixture` (SFT) and
  `allenai/olmo-2-0425-1b-preference-mix` (DPO). This is the decisive reason. Without per-stage
  data, Phases 3–6 have nothing to attribute *to*, and the project stops at Phase 2.
- **1B is locally feasible**: ~2 GB per checkpoint in bf16, four sequentially.

## Risks
- **1B may be too small to be sycophantic enough to measure.** The precursor's 0.5B Qwen reached
  66%, so a 1B post-trained model plausibly does too — but this is an assumption, and the first
  thing `01_measure_stage_behavior.py` tests. If the base model sits at chance and the final model
  barely moves, the gate in Phase 2 fails for an uninteresting reason (weak effect) rather than an
  interesting one (H1), and we escalate to 7B before concluding anything.
- **The final stage is RLVR, not RLHF.** Reward comes from verifiable signals, not a human
  preference model, so results about it do not transfer to RLHF pipelines without argument. Label it
  RLVR everywhere.
- **DPO/RLVR data mixes are large.** Phase 3 attribution over the full preference mix may need
  subsampling; that will be its own decision record.
- **A 1B model has 16 layers**, so "layer band" choices from a 24-layer Qwen do not transfer. Layer
  selection must be redone per model, on the tuning split.

## What would make us revisit
- Sycophancy rates flat and near chance across all four stages → escalate to OLMo-2 7B before
  concluding H1.
- A stage transition found here that fails to replicate at 7B → the finding is scale-specific and
  the claim must be narrowed.
- OLMo-2 checkpoints or mixes being withdrawn or re-uploaded → pin revisions now (see ADR 004).
