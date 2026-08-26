# ADR 010 — Read activations through the same interface you write them to

**Status:** accepted · 2026-08-26 · supersedes nothing · found by EXP-014 Phase 1 pre-flight

## Context

EXP-014 patches a donor condition's residual stream into a recipient run. The first pre-flight run
of the identity test — patch a run with **its own** activation, which must be an exact no-op —
failed:

```
selfcheck: worst |C_L| = 6.25e-01 over 6 checks -> FAIL
```

Layers 0 and 8 were perfect. Layer 15 was not:

| layer | cos(donor, what the hook sees) | ‖donor‖ | ‖hook sees‖ |
|---|---|---|---|
| 0 | 1.000000 | 3.01 | 3.01 |
| 8 | 1.000000 | 12.44 | 12.44 |
| **15** | **0.972041** | **97.92** | **47.65** |

**Cause.** The donor was read from `HFAdapter.residual_final_token`, which returns
`output_hidden_states[1:]`. HuggingFace applies the model's **final RMSNorm** before appending the
last of those. So its layer `n_layers-1` is the *post-norm* state, while every earlier layer is the
raw block output. The patch hook writes to the raw block output. Two different objects, same index.

This is not a HuggingFace bug — it is a documented property of `LlamaModel.forward` and its
descendants. It is our convention bug: we read through one interface and wrote through another and
assumed they agreed.

## Decision

1. **Patching, steering and ablation source their activations through forward hooks on
   `adapter.layers()`** — the same modules they write to — and derive the token position the same
   way the writer does (`len(tokenizer.encode(prompt)) - 1`). A read/write mismatch then cannot
   arise, rather than being something we remember to check.
2. **`residual_final_token` keeps its current behaviour** and carries the caveat in its docstring.
   It is fine for representation analysis (probes, subspace estimation), where the post-norm last
   layer is a legitimate — if different — representation. It is not fine as a patch source.
3. **The identity test runs before every localization** (`patch_localization.selfcheck`) and a
   failure aborts the run. It costs a few seconds.

## Consequences for existing results

Checked, not assumed:

- Every reported subspace result — EXP-001 spectrum, split stability, group capture, EXP-005
  dormant direction — uses **layer 13**. Unaffected.
- Layer 15 appears only in the EXP-001 layerwise probe sweep. Its test Pearson (base 0.853,
  SFT 0.916) sits in line with layers 12–14 in both checkpoints. No reported number changes.

**Nothing is withdrawn.** This is recorded because the convention was undocumented, not because a
result moved.

## Why this is written down

The project's recurring failure mode is not bad statistics, it is unvalidated inputs — see
`docs/consolidation_plan.md`. This is the same shape as the padding bug that invalidated
EXP-001/004/005: an indexing/convention assumption that was never tested because it looked obvious.
The countermeasure is the same one: a cheap mechanical test that fails loudly, run before the
science, not after.
