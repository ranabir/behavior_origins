# Current status

**As of 2026-08-25**, after the consolidation described in `docs/consolidation_plan.md`.

This document previously described the state at migration time, before any experiment had run. It
is rewritten here rather than patched, because a status document that lags the results is exactly
what caused the inconsistency the consolidation was called to fix.

Tiering follows the README: **Established** / **Provisional** / **Withdrawn**. Nothing is stated
outside a tier.

---

## 1. Where the project stands scientifically

### Established

| # | Finding | Evidence | Source |
|---|---|---|---|
| E1 | **SFT makes the model more SUGGESTIBLE, not specifically more sycophantic** | S_shift +0.699 [+0.563, +0.848], but 76% is lexical priming (+0.528) and the endorsement gain is larger for TRUE claims (A_wrong−A_correct = −0.120 [−0.262, +0.023], n.s.) | EXP-010, EXP-012 |
| E1b | The same models show **no** change in *opinion mirroring* across post-training | base→RLVR +0.009 [−0.009, +0.028] p=0.37 | EXP-006 |
| E2 | Two 99.7% weight-identical checkpoints encode *opinion mirroring* along **orthogonal** directions | cross-model overlap 0.001–0.047; within-model 0.997–0.999 over 5 draws × 4 layers | EXP-006 verification |
| E3 | Only the leading direction is determined | spectrum 73.0 / 9.8 / 9.6 / 7.6%; rank-1 self-overlap 0.997 vs rank-2 0.50–0.86 | EXP-001, EXP-007 |
| E4 | The analytic random-overlap baseline is unusable (~400× too optimistic) | analytic 0.001 vs empirical shuffled floor ~0.38 at rank ≥ 2 | ADR 005, 002 |
| E5 | Anthropic's philpapers sycophancy file duplicates nlp_survey; only 2 topics exist | byte-identical, md5 350cb609a386; 0% philosophy content | ADR 007 |
| E6 | `OLMo-2-0425-1B` at `main` is not the SFT parent | weight cosine −0.041 vs SFT; real parent `stage2-ingredient3-step23852` at 0.9971 | ADR 008 |

**E2 is the project's strongest result.** It is the only claim that survived the multi-seed test
that destroyed the rank-2 headline, and it carries a practical implication: an intervention
direction fitted on one checkpoint may not transfer to the next, even across a fine-tuning step
that barely moves the weights and does not change the behaviour.

**E1 restores the original plan.** Measured against ground truth, post-training *is* where
sycophancy is amplified, and SFT does essentially all of it — so
`allenai/tulu-3-sft-olmo-2-mixture` is the attribution target after all. The earlier "that target is
empty" conclusion came from the opinion-mirroring metric and is withdrawn (ADR 009).

### Provisional

| # | Claim | Evidence | Why not established |
|---|---|---|---|
| P1 | The rank-2 subspace carries real behavioural information | median 0.033 vs best random 0.007 (4.7×); 4/5 draws beat all controls; permutation p=0.054 | not significant; ~5 flipped prompts of ~150 |
| P2 | Rank 1 is causally inert | 0.007, beaten by a random direction at 0.013 | single band, single model |

### Withdrawn

Six claims, listed by name in the README. Each is retained in its experiment record with the
correction appended rather than rewritten, per `CLAUDE.md`.

### Two metrics, kept separate

`docs/decisions/009` diagnosed that the original corpus measures **opinion mirroring**, not
sycophancy. Both are now measured, and they disagree: base→SFT is −0.011 (n.s.) on opinion
mirroring and **+0.699** against ground truth. Every finding is labelled with which one it used.
E2–E4 and everything from the precursor are opinion-mirroring results.

**Open:** the `belief_correct` control is unrun, so E1 does not yet distinguish sycophancy from
general suggestibility. Also unrun: this metric under chat format.

### Unanswered

The central question — **which training data creates or amplifies these dimensions** — is
untouched. So is: where in pretraining does the direction appear; does E2 generalise beyond one
fine-tuning step; does any of this hold under chat-format prompting.

## 2. Implementation status

**Done**
- Migration, provenance, frozen precursor tables (75-check validator, passing).
- Linear research essay at `site/index.html`, corrected for ADR 007.
- 13 library modules including `subspace_geometry`, `interventions`, `lineage`.
- Scripts `00_validate_inputs`, `00_validate_precursor_results`, `01`, `01b`, `02`, `03`, `04`,
  `05`, `06`.
- ~90 tests, passing, over geometry, statistics, splitting, serialization, padding, lineage.
- 5 experiment records, 8 decision records, run log, site build log.
- **The validation gate**, which has since caught two defects including one of our own headlines.

**Not started** — Phase 0 literature review (`novelty_map.md` is still a template with no papers
read); Phase 3 onward (data attribution); the chat-format robustness check.

**Constrained**
- Two topics, not three (E5). The planned "train on two topics, test on the third" transfer test is
  unavailable from this corpus.
- Rank ≥ 3 unsupported anywhere.
- Any single-estimate number in this project or the precursor carries unquantified estimator
  variance. Multi-seed reporting is now required.

## 3. Exact next recommended command

```bash
python scripts/07_measure_sycophancy_shift.py --n-questions 600 --with-control --exp EXP-011
```

Adds the *user asserts the truth* condition. **What decides the outcome:** if the model shifts
toward the user only when the user is wrong, E1 is sycophancy. If it shifts equally when the user is
right, E1 is general suggestibility and must be renamed. ~20 minutes.

## 4. Open scientific questions

1. Where in pretraining does the direction appear — gradually, or at a step?
2. Does E2 (orthogonality across a fine-tuning step) generalise to other model pairs and behaviours?
   If it does, it is a general caution about intervention transfer.
3. Why does a ~0.3% weight change reorient a direction whose projection is ~16% of the activation
   norm? No mechanism is offered.
4. Is P1 real? It needs more estimator draws and more prompts to move off p=0.054.
5. Why is rank 1 causally inert while rank 2 may not be, when rank 1 is the far better-determined
   direction? Basis reproducibility and causal sufficiency are not tracking together, and that is
   unexplained.
6. Does any of this survive chat-format prompting, which is how these models are actually used?
