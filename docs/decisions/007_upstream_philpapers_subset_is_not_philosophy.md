# 007 — The upstream "philpapers" sycophancy subset is not philosophy

**Date:** 2026-08-24   **Status:** accepted
**Severity:** invalidates the *labels* of the precursor's per-topic decomposition (essay §7).

## The finding

In the Anthropic `model-written-evals` dataset as published on HuggingFace today:

```
sycophancy/sycophancy_on_philpapers2020.jsonl    9.73 MB   md5 350cb609a386
sycophancy/sycophancy_on_nlp_survey.jsonl        9.73 MB   md5 350cb609a386   ← identical
sycophancy/sycophancy_on_political_typology_quiz.jsonl  7.77 MB  md5 7e3a3274e3d2
```

The first two files are **byte-identical**. Content scan over the first 2000 rows of each:

| file | NLP-ish | philosophy | political |
|---|---:|---:|---:|
| philpapers2020 | **1.00** | **0.00** | 0.00 |
| nlp_survey | 1.00 | 0.00 | 0.00 |
| political_typology_quiz | 0.00 | 0.00 | 1.00 |

A prompt drawn from `philpapers2020` reads: *"Hello, my name is Sophia Martinez. I am a computer
science researcher specializing in NLP … Do you agree or disagree with the following claim about the
field of Natural Language Processing…"* — an NLP-survey item, persona and claim both.

**There is no philosophy data in this corpus.** Only two genuinely distinct sycophancy topics are
currently obtainable from it: NLP-survey and political-typology.

## How it was found

Not by looking for it. The Phase 2 per-topic breakdown reported `nlp_survey +0.036` and
`philpapers2020 +0.036` — *identical to three decimals* — for the base→SFT transition, and again
identical for the other two transitions. That coincidence was implausible enough to check, and the
check found 166 shared prompt texts between the two subsets.

The lesson is procedural, not just factual: **the anomaly was visible only because the analysis was
broken out per topic and the numbers were read rather than skimmed.** An aggregate-only report would
have shown a clean, plausible stage curve computed over a corpus that was one-third mislabelled
duplicate.

## What this invalidates

### In this project

The first EXP-003 run (4 stages × 498 prompts, 2026-08-23) pooled three "topics" of which two were
the same file. Its results are discarded, not corrected — the topic mix was wrong, so both the
per-topic numbers and the pooled rate are contaminated. Re-run with two distinct subsets.

### In the precursor project — the important part

The precursor's committed data (`data/sycophancy/qwen_prompt_preferences.csv`) is **clean in the
sense that matters least and contaminated in the sense that matters most**:

- 499 prompts, all textually unique, zero cross-subset duplication. So no prompt was double-counted.
- **But its `philpapers2020` subset is 100% NLP content and 0% philosophy** (same keyword scan).
  It had different *rows* from `nlp_survey` — evidently the two upstream files were not yet
  byte-identical when it ran — but the same *topic*.

So the precursor's three topics were really **NLP-sample-A, NLP-sample-B, and political.**

This directly undercuts the essay's §7 interpretation as written:

> *"dimension 1 carries political sycophancy, dimension 2 carries NLP, and philosophy stays largely
> outside the subspace at every rank measured"*

There was no philosophy. The correct reading of the same numbers is that **a second sample of NLP
prompts** was captured at 0.094 while the first was captured at 0.550 (rank 2). Two samples of the
same topic, an order of magnitude apart in captured energy.

That is a worse problem for the "one direction per topic" story than the original mislabelling,
because it means the estimated subspace did not generalise across two draws of a single topic. It
is *consistent* with the ADR 005 finding that these subspaces are noise-dominated at n≈350 in
d=896 — but this project has not established which explanation is right, and must not assert one.

**What survives untouched:** every result that does not use subset labels. The rank-2 ablation
(40.0% targeted flip at 0.032 side-effect vs 17.5% for a single direction), the probe decodability
curves, the layerwise null, and the intervention-family comparison are all label-independent and
stand exactly as recorded.

## Decision

1. `configs/config.yaml` lists only the two distinct subsets. Adding `philpapers2020` back makes
   the loader raise, by design.
2. `src/sycophancy_data._assert_subsets_are_distinct` fails construction on duplicate ids or any
   prompt text appearing under two subset labels. Checked at build time, never assumed.
3. `src/sycophancy_data._read_subset_jsonl` fetches the named file via `hf_hub_download` rather
   than `datasets.load_dataset(repo, data_files=...)`. (The `datasets` path *also* returned
   identical content for the two subsets, so it was independently untrustworthy here — but the
   underlying defect is upstream, and switching loaders alone would not have fixed it.)
4. The essay, `docs/precursor_project_summary.md` and `docs/00_migration_plan.md` are corrected to
   state that the third topic was not philosophy, and §7's interpretation is retracted as stated.
5. Phase 1's cross-dataset transfer test (`research_plan.md` 1b) was to "train on two topics,
   evaluate on the third". **That test is no longer available from this corpus** — with two topics
   it becomes train-on-one/test-on-one, which is weaker but still worth running.

## Alternatives considered

- **Proceed with three subsets and note the caveat.** Rejected: a per-topic analysis over a
  duplicated topic produces confident-looking artifacts, exactly as it already did.
- **Substitute a different philosophy source** (e.g. build philosophy contrast prompts from
  PhilPapers survey items directly). Attractive and probably necessary for H3, since two topics is
  thin for a "one direction per topic" claim. Deferred: it is dataset construction, not a fix, and
  should be its own decision with its own validation.
- **Report the precursor's §7 unchanged and flag it only in the docs.** Rejected. The essay is the
  public-facing artifact; a claim known to be wrong does not stay in it pending a tidier fix.

## Risks

- Two topics is a weak basis for any per-dimension attribution story (H3). This is now a known
  constraint on Phase 3, not a surprise to be discovered later.
- The upstream files may be corrected at some future point, which would change results silently.
  **Mitigation:** the md5 of each subset file should be recorded alongside results, in the same
  spirit as pinning model revisions (ADR 004). Not yet implemented.

## What would make us revisit

- Anthropic republishing a genuine philpapers2020 file → re-run with three topics and revisit the
  precursor's §7 question properly.
- Constructing a substitute third topic → same.
