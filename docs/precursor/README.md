# Frozen precursor documents — read with the corrections below

These three files are **verbatim copies** of the precursor project's own write-ups, preserved
unedited so the original record stays intact. They therefore contain claims this project has since
found to be wrong. They are not corrected in place; the corrections live here.

| Precursor claim | Status | Where corrected |
|---|---|---|
| "Sycophancy is a union of topic-specific directions — roughly one direction per topic" | **retracted** | `docs/decisions/007` — the "philpapers" subset contains NLP content, not philosophy, and is byte-identical to the nlp_survey file upstream. There was no third topic. |
| "Philosophy stays under-captured, which caps the flip near 40%" | **retracted as stated** | same. What the numbers show is *two samples of the same topic* captured 0.550 vs 0.094 — a harder result, not an easier one. |
| "A rank-2 subspace flips 40% of answers at 0.032 side-effect" | **reported, never controlled** | `docs/experiments/EXP-007*` — never stability-tested, never run against a random-subspace control, and a single estimator draw. This project's own 10× version of that claim collapsed under exactly those tests. |
| "Flip climbs monotonically with rank" (in `subspace_ablation_results.md`) | already self-corrected by the precursor | the scaled n=60 run in `subspace_interpretation_results.md` supersedes it |

**Unaffected and still standing:** everything that does not use subset labels — the probe depth
profile, the layerwise patching null, the intervention-family comparison, the side-effect scores.

The machine-readable tables these documents describe are in `results/precursor/tables/` and are
checked by `scripts/00_validate_precursor_results.py` (75 checks). The numbers are accurate; it is
some of the *interpretations* that did not survive.
