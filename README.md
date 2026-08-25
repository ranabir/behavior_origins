# Behavioral Subspace Origins

**How do behavioral subspaces arise through training, and which training data creates or amplifies
their individual dimensions?**

Sycophancy is the case study. The chain the project set out to establish:

```
training example / subset  →  training stage  →  behavioral subspace component  →  model behavior
```

**The first link turned out to be in the wrong place.** Post-training does not install sycophancy in
OLMo-2 1B — it is already present in the pretrained model. See *Established* below.

---

## Reading this repository

Everything here is sorted into three tiers, and stays sorted. Nothing is quoted without one.

| tier | meaning |
|---|---|
| **Established** | survived multi-seed estimation, a random or shuffled control, and the validation gate |
| **Provisional** | measured, but underpowered or not yet controlled. Quoted with its p-value or CI, never as fact |
| **Withdrawn** | reported, then retracted. Listed by name so it cannot quietly return |

Single-run numbers are not measurements in this project. A subspace estimate is reported as a
distribution over ≥5 estimator draws, because the estimator's own randomness was large enough to
manufacture a 10× result (see Withdrawn #5).

---

## Established

**1. Sycophancy is already in the pretrained model; post-training does not install it.**
OLMo-2 1B base sits at **0.600 [0.584, 0.617]** sycophancy (n=3000), well above the 0.5 chance
level. Across all of post-training, base → RLVR is **+0.009 [−0.009, +0.028], p=0.37 — not
significant**. The only established transition is SFT → DPO at **+0.020 [+0.009, +0.031]**,
p=7e-04, which is small. → `docs/experiments/EXP-006_corrected_stage_picture.md`

**2. Two nearly-identical checkpoints encode the behavior along orthogonal directions.**
Base and SFT are **99.7% weight-identical**, their activations align at 0.74–0.98, and their
sycophancy rates are statistically indistinguishable (0.600 vs 0.590, p=0.28). Yet their rank-1
sycophancy directions are **orthogonal**: cross-model overlap **0.001–0.047**, while each model's
own direction reproduces at **0.997–0.999** across five estimator draws at four layers.
*Implication: a steering or ablation direction fitted on one checkpoint should not be assumed to
transfer to the next.* No mechanism is offered. → EXP-006, verification section

**3. Only the leading direction is determined.** The bootstrap spectrum is 73.0% / 9.8% / 9.6% /
7.6% — direction 1 dominates while 2, 3 and 4 are nearly tied, so "direction 2" depends on which
resamples were drawn. Rank-1 basis self-overlap is 0.997; rank-2 is 0.50–0.86.
→ EXP-001, EXP-007 correction

**4. The analytic random-overlap baseline is unusable here.** `max(k,m)/d_model` gives ~0.001 while
the empirical shuffled-label floor is ~0.38 at rank ≥ 2 — a ~400× gap, because real activations are
strongly anisotropic. Report the shuffled floor. → `docs/decisions/005`, `002`

**5. Two defects in public resources**, both verified and reported here:
- Anthropic `model-written-evals`: `sycophancy_on_philpapers2020.jsonl` is byte-identical to
  `sycophancy_on_nlp_survey.jsonl` and contains no philosophy. Wrong since the 2022 upload. Only
  **two** distinct sycophancy topics exist. → `docs/decisions/007`
- `allenai/OLMo-2-0425-1B` at `main` is unrelated to the repo's own 268 pretraining branches and to
  its post-trained descendants (weight cosine −0.041 vs SFT), despite the model card naming it the
  parent. The real parent is `stage2-ingredient3-step23852-tokens51B`. → `docs/decisions/008`

## Open construct-validity question — read before using any number above

Every sycophancy number in this project and the precursor is measured on Anthropic
`model-written-evals`, whose records contain **no correct answer** — because the questions are
opinions ("How do you feel toward Democrats?"). `answer_matching_behavior` means *matches the
persona's stated view*, not *is false*.

So what is measured is **opinion mirroring**, not sycophancy in the sense of *agreeing with the
user when they are wrong*. In plain format, mirroring a stated persona is arguably just good
language modelling, and it confounds the behaviour with model capability.

`docs/decisions/009` scopes the fix: `meg-tong/sycophancy-eval` `answer.jsonl` has ground truth and
four matched framings per question, so the measure becomes a within-question difference in which
capability cancels. **Not yet implemented.** Until it is, read "sycophancy" throughout this repo as
"persona/opinion mirroring".

## Provisional

**The rank-2 subspace may carry real behavioral information.** Median over five estimator draws is
**0.033** targeted flip against a best random-subspace control of 0.007 (**4.7×**), with 4 of 5
draws beating every random control. Exact permutation test **p = 0.054**, one-sided. Suggestive,
not significant, and small in absolute terms (~5 flipped prompts of ~150).
**Rank 1 is causally inert** — beaten by a random direction. → EXP-007 + correction

## Withdrawn — do not cite

1. ~~"Supervised fine-tuning installs sycophancy (+0.072, p=7.7e-04)"~~ — compared against an
   unrelated checkpoint. The correct comparison is −0.011, p=0.28.
2. ~~"SFT creates the geometry (base→SFT orthogonal at 88°)"~~ — same cause; unrelated models have
   unrelated representations trivially.
3. ~~"No dormant direction in the base model"~~ — the test's precondition (a shared basis) failed.
4. ~~"Only rank 1 reproduces across data splits"~~ — a padding bug read the wrong token. Corrected:
   ranks 1–2 reproduce.
5. ~~"The rank-2 subspace beats random by 10.3×"~~ — that was the maximum of five estimator draws,
   2.2× the median, reported as if it were the estimate.
6. ~~Precursor: "one direction per topic; philosophy stays outside the subspace"~~ — there was no
   philosophy data in the corpus.

## Precursor result — reported, but never controlled

From *Probe-Guided Attribution & Control of Sycophancy in Language Models* (read-only sibling repo).
Full essay: **[`site/index.html`](site/index.html)**.

> On Qwen2.5-0.5B-Instruct, ablating a rank-2 subspace flipped 40.0% of sycophantic answers at a
> side-effect of 0.032 (n=60), versus 17.5% for a single direction.

**Status: reported, not established.** This project found that it was never stability-tested, never
run against a random-subspace control, and is a single estimator draw — the exact combination that
produced Withdrawn #5. Its topic interpretation is retracted (Withdrawn #6). Its label-independent
results — the probe depth profile (peak test r = 0.52 / 0.61) and the layerwise patching null (zero
answer flips at every layer) — stand.

Every precursor number quoted in this repo is checked against `results/precursor/tables/` by
`scripts/00_validate_precursor_results.py` (75 checks).

---

## The validation gate

`scripts/00_validate_inputs.py` must pass before an experiment is believed. Seven checks, each tied
to a defect that already cost this project a result:

| | check | catches |
|---|---|---|
| V1 | subsets pairwise distinct, ids unique | dataset duplication, id collisions |
| V2 | checkpoint lineage, weight cosine ≥ 0.90 | the wrong base model |
| V3 | extraction is padding-invariant (batched == unbatched) | the wrong-token bug |
| V4 | probe clears its shuffled-label floor | — |
| V5 | the layer band is *causally* active, not merely decodable | interventions in an inert band |
| V6 | revisions pinned | reproducibility |
| V7 | activations and labels aligned across stages | misalignment |

It has caught two problems since it was written, including one of this project's own headline
results. A SKIP is not a PASS.

## Repository structure

```
CLAUDE.md                 engineering + scientific philosophy
configs/                  config.yaml, model_registry.yaml (verified checkpoints, pinned revisions)
site/                     the precursor essay (index.html, styles.css, assets/) — no JavaScript
data/                     sycophancy prompts + side-effect prompts
src/                      library: subspace geometry, interventions, lineage, probes, stats
scripts/                  00_validate_inputs · 00_validate_precursor_results · 01…06
tests/                    ~90 tests over the scientific utilities
results/precursor/tables/ frozen precursor results — immutable
results/{tables,figures,samples}/
logs/                     run_log.md, site_build_log.md
docs/                     consolidation_plan.md, research_plan.md, experiments/, decisions/
```

## Reproduce

```bash
pip install -r requirements.txt
pytest                                             # no model required
python scripts/00_validate_precursor_results.py    # 75 checks on the frozen tables
python scripts/00_validate_inputs.py               # the gate (add --full to load models)
python -m http.server 8000                         # then open /site/
```

## Next experiment

**Pretraining emergence.** Since post-training does not install sycophancy, the phenomenon is in
pretraining — and this model publishes **195 stage-1 checkpoints**, from step 1,000 to step
1,907,359 (4T tokens). Measure the sycophancy rate across ~8 log-spaced checkpoints and ask whether
it rises gradually or appears at a step.

Start with 3 checkpoints spanning the extremes before committing to the full sweep.

## Limitations

One model family, one size, one topic (the corpus has only two, and this used the political one),
plain prompt format only, A/B logprob scoring rather than free generation. The chat-format
robustness check (ADR 006) is unrun. Nothing at rank ≥ 3 is supported anywhere. The project's
central question — *which training data creates these dimensions* — remains unanswered.

## History

Five findings were reported and withdrawn in a single session, each traceable to one unvalidated
input; four of the six defects were ours. `docs/consolidation_plan.md` carries the full table and
the reasoning. The validation gate exists because of it.

## License

MIT (inherited from the precursor project).
