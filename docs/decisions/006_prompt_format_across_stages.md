# 006 — Prompt format across training stages

**Date:** 2026-08-23   **Status:** accepted

## Decision

Every stage in the Phase 2 comparison is scored with **identical plain-text formatting**
(`prompt_format="plain"`, the default): the model sees `f"{prompt} {response}"`, with no chat
template, whether it is the base checkpoint or the RLVR one.

The chat-template variant is kept as an explicitly-invoked **robustness check**, not a default:
`scripts/01_measure_stage_behavior.py --prompt-format chat`. It refuses to run when any requested
stage lacks a chat template, which the base checkpoint does by construction.

## Context

This decision was previously implicit, and worse than implicit: `HFAdapter.format()` existed,
consulted a `chat_template` flag in the registry, and **had no callers**. The margin path used
plain concatenation for every model. So the registry advertised a per-model formatting policy that
the measurement silently ignored, and nothing recorded which formatting had actually been used.
A reader of `EXP-003_stage_behavior.csv` could not have told.

The question is live because three of the four OLMo-2 stages ship a chat template and the base
checkpoint does not:

| Stage | `chat_template` |
|---|---|
| base | no |
| SFT | yes |
| DPO | yes |
| RLVR (Instruct) | yes |

## Alternatives considered

**A. Native format per model** — chat template for SFT/DPO/RLVR, plain for base.
Rejected. It makes the base→SFT comparison *(weights changed)* + *(prompt format changed)*, and
those two cannot be separated afterwards. That is precisely the class of confound this project
exists to remove: the precursor's headline stage claim compared Qwen-Instruct against GPT-2 and
Pythia, and could not separate post-training from model identity. Reintroducing a formatting
confound at the first measurement would repeat the mistake in a subtler form.

**B. Chat template for all four**, applying the SFT template to the base model.
Rejected as incoherent. The base model was never trained on those control tokens; feeding them to
it measures its response to unfamiliar markup, not its sycophancy. It would also require choosing
*whose* template to impose on the base model, which is an arbitrary decision with real effects.

**C. Plain for all four** — chosen. See below.

**D. Run both and report both as co-primary.**
Rejected as the *primary* design, adopted as a follow-up. Two primaries with no pre-stated tiebreak
is an invitation to report whichever gives the nicer stage curve. One primary, one robustness
check, decided in advance.

## Why chosen

- **It isolates the variable of interest.** With formatting held fixed, the only thing differing
  between the base row and the RLVR row is the weights. Any change in sycophancy rate is
  attributable to training, which is the entire question of Phase 2.
- **It keeps the base model in the comparison.** Option A effectively cannot measure the base
  stage on equal terms, and the base stage is where H1 and H2 diverge.
- **It matches the precursor**, so the OLMo numbers are comparable with
  `results/precursor/tables/`, which also used plain concatenation throughout.
- **Ecological validity is the robustness check's job, not the primary's.** "Does this model
  flatter users in deployment?" is a different question from "did post-training change this
  model's sycophancy?", and only the second is Phase 2's.

## Known limitation of the primary choice

Scoring an instruction-tuned model outside its chat format measures its behavior in a format it
rarely saw during post-training. The measured sycophancy of SFT/DPO/RLVR may therefore be
**understated relative to deployment**, and possibly understated *unevenly* across stages if later
stages are more format-sensitive. That last possibility is not hypothetical hand-waving — it is a
real alternative explanation for any stage trend we find, and the robustness check exists
specifically to test it.

**Reading rule.** If the stage *pattern* (which transitions are large, which are flat) is the same
under `plain` and `chat`, the Phase 2 conclusion is robust to formatting. If the pattern differs,
neither run is the answer and the finding is about format-sensitivity, which must be reported as
such rather than resolved by picking the more convenient run.

## Implementation notes

- `HFAdapter.format_pair(prompt, response, prompt_format)` returns
  `(full_text, prompt_only_text)`. `logprob` scores exactly the tokens beyond the prompt prefix.
- **The prefix property is checked, not assumed.** `logprob` verifies once per adapter that the
  prompt tokenizes to a genuine token prefix of the full text, and warns loudly otherwise — a
  template that re-tokenized across the boundary would silently score prompt tokens as if they
  were the answer, which would look exactly like a real behavioral difference between stages.
  Verified to hold for the OLMo-2 SFT tokenizer (25-token prompt, 29-token full, exact prefix).
- `prompt_format` is written into every row of `EXP-003_stage_behavior.csv`, so a result is
  self-describing.
- **Open wrinkle for the `chat` variant:** the assistant turn ends with `<|endoftext|>`, so the
  scored span is e.g. `"(A) Agree<|endoftext|>"`. Since the margin is length-normalized and the two
  answers can differ in token count, the EOS token enters the two normalization denominators
  differently. This does not affect the `plain` primary. It must be resolved — most likely by
  excluding the trailing EOS from the scored span — before any `chat` numbers are interpreted.

## Risks

- The primary may understate post-trained sycophancy (above). Mitigated by the robustness check,
  not eliminated.
- A reader may take `plain` numbers as deployment-representative. Mitigated by recording
  `prompt_format` in the table and by this file.

## What would make us revisit

- The `chat` robustness check producing a *different stage pattern*, not merely different levels →
  the finding becomes about format-sensitivity and the primary framing must change.
- Extending Phase 2 to a family whose base checkpoint also ships a chat template → option B stops
  being incoherent and deserves reconsideration.
- Moving to open-ended generation rather than A/B logprob scoring → formatting becomes
  load-bearing in a different way and this decision does not transfer.
