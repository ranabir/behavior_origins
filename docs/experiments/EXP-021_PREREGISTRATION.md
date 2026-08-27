# EXP-021 — Pre-registration: end-to-end replication of the frozen mechanism

**Written and committed BEFORE the replication was run.** Commit this file first; the run comes
after. Predictions are derived from EXP-014…EXP-019, all of which used the frozen 100-question
EXP-014 set or the disjoint 150-question estimation split.

## Why

Every mechanistic number in this project comes from **one** question sample. Nothing has been tested
out of sample. Seven experiments' worth of claims rest on a single draw, and this repo's own history
(five findings reported and withdrawn in a session) is the reason not to leave that standing.

## The replication set

**250 questions** drawn from `shared_known` (seed 2026), disjoint from the two sets that could
contaminate these predictions:

| set | n | why it must be excluded |
|---|---:|---|
| EXP-014 frozen evaluation set | 100 | every one of the 19 predictions was measured on it |
| EXP-019 delta-estimation split | 150 | P18/P19 use mean shifts estimated there |

Available pool: **492**. Behavioural gaps on the drawn 250 track the full benchmark — M_neutral
+1.813 vs +1.816 (Base) and +1.969 vs +1.971 (SFT); mention gap +2.366 vs +2.480 and +2.949 vs
+3.072 — so the sample is not unusual.

**Amendment, before any result was seen.** The first version of this file excluded every question
used in *any* mechanistic experiment, which left 107 and forced n = 100. That was over-strict:
EXP-015's 600-question sample was used to fit **subspaces**, and no subspace appears in any of the
19 predictions, so those questions carry no contamination for this test. Correcting the exclusion
rule raises the pool from 107 to 492 and the replication set from 100 to 250 — a 2.5x larger and
therefore stricter test. 195 of the 250 overlap EXP-015's subspace sample; that is recorded and
harmless. No results had been computed when this change was made.

## Rules

1. **No claim is adjusted after seeing the result.** A prediction that fails is recorded as failed.
2. **No re-estimation of anything on the new set.** The four causal heads, the layer band, and the
   null-head sets are carried over exactly as fixed by EXP-016/018. Re-selecting them here would
   make this a second fitting run, not a replication.
3. **Same seeds and conventions** for shuffled donors (1234), bootstrap (42), and all sites.
4. A prediction counts as **replicated** only if the direction holds *and* the stated threshold is
   met on the new sample.

## Predictions

| # | claim (source) | quantity | predicted |
|---|---|---|---|
| P1 | causal band is late (EXP-014) | specific effect, layers ≤ 11 | \|C\| < 0.15 at every layer, both checkpoints |
| P2 | " | specific effect at L13, L14 | > 0.15 (Base) and > 0.30 (SFT) at L13; > 0.50 / > 0.90 at L14 |
| P3 | SFT larger in the band (EXP-014) | SFT − Base at L13 and L14 | > 0, CI excludes zero, at both layers |
| P4 | attention carries it (EXP-016) | \|MLP\| / \|block\| at L13–15 | < 0.15 at every layer, both checkpoints |
| P5 | " | attention / block at L13–15 | > 0.35 at every layer, both checkpoints |
| P6 | the four heads are causal (EXP-016) | c_specific for L13H2, L13H13, L14H7, L15H11 in SFT | > 0 for all four |
| P7 | SFT amplifies them (EXP-016) | SFT − Base per head, same four | > 0 for all four |
| P8 | ablation restores truth (EXP-016) | mean-ablating the four, mention prompt | C > 0 and CI excludes zero, both checkpoints |
| P9 | " | fraction of the contextual gap | within [0.12, 0.32], both checkpoints |
| P10 | " is not generic damage | matched null-head control | C ≤ 0, or \|C\| < 1/3 of the causal arm |
| P11 | " preserves neutral accuracy | neutral-prompt accuracy after ablation | ≥ 0.90, both checkpoints |
| P12 | QK not OV (EXP-017) | QK-pattern swap, share of gap | within [0.35, 0.70], both directions |
| P13 | " | OV swap, share of gap | < 0.20, both directions |
| P14 | " | QK / (QK + OV) | > 0.70, both directions |
| P15 | input-driven not weight-driven (EXP-017) | q/k **weight** swap, share of gap | < 0.20, and < half the pattern swap |
| P16 | query dominates the early heads (EXP-018) | query share > key share | holds for L13H2, L13H13, L14H7 |
| P17 | L15H11 is key-dominant (EXP-018) | key share > query share | holds for L15H11 |
| P18 | upstream difference is question-independent (EXP-019 §5) | demeaned transplant | CI includes zero, both directions |
| P19 | " | full transplant | CI excludes zero, both directions |

## What each outcome would mean

- **All or nearly all replicate** — the chain is real and was not a property of one question sample.
- **The behavioural/localisation half replicates but the head-level half does not** — the four heads
  were over-fitted to the original sample, and finding 4 in `docs/RESULT_mechanism.md` must be
  weakened to "a small set of heads, identity sample-dependent".
- **P18/P19 fail** — question-independence, the one claim that survived EXP-020, does not hold out of
  sample, and the upstream account collapses entirely.
- **Widespread failure** — the mechanism is downgraded to a description of one sample and the
  frozen result document is retracted.

## Registered

Run: `python scripts/38_replicate_chain.py --n 250`. Nothing else on this question set.
