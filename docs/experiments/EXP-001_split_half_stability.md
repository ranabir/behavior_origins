# EXP-001 — Does the sycophancy subspace survive an independent data split?

**Phase:** 1a   **Status:** done   **Created:** 2026-08-24
**Hypotheses addressed:** none directly — this is the **precondition** for H3 and H4. Attributing
a behavioral dimension to training data requires the dimension to be a reproducible object.

## Question
If we estimate the subspace twice, from disjoint halves of prompts drawn from the *same topic*, do
we get the same subspace?

## Hypothesis
Stated before the run: the leading direction reproduces; higher ranks degrade gracefully. If even
rank 2 fails, the precursor's rank-2 story and the whole per-dimension programme are in trouble.

## Why this experiment matters
It was prompted by the ADR 007 correction. The precursor's two NLP samples gave captured energies
of 0.550 and 0.094 — an order of magnitude apart for what turned out to be the *same topic*. Either
the subspace does not generalise across draws, or the estimator is noise-dominated (ADR 005). This
test separates those, and it gates whether adding more topics is worth doing at all.

## Model / checkpoint
`allenai/OLMo-2-0425-1B-SFT` @ `0d85a3d037876ce6ac7d4311d994400fc66ac27f`, float32 on MPS.
SFT chosen because EXP-003 showed it is where sycophancy appears.

## Dataset
`sycophancy_on_political_typology_quiz` **only** — one topic, deliberately, so that any failure
cannot be blamed on topic mixing. 3000 prompts → 2100 train / 450 val / 450 test.
Sycophancy rate 0.590 [0.573, 0.608], n=3000.

## Split
The 2100 train activations are permuted (seed 42) and cut into two **disjoint** halves of 1050.

## Method
Layer chosen on the tuning split (layer 13, peak val Pearson 0.253). Bootstrap difference-of-means
→ SVD → rank-k basis, 60 resamples. Overlap = mean cos² of principal angles.

Three conditions per rank, which is what makes the result readable:

| condition | construction | meaning |
|---|---|---|
| **split_half** | disjoint halves, real labels | the measurement |
| **same_data_ceiling** | identical data, different estimator seed | ceiling — estimator noise only |
| **shuffled_floor** | disjoint halves, **shuffled** labels | empirical floor — chance, on real activations |

## Baselines
The shuffled floor is the operative one. The analytic `max(k,m)/d_model` is also reported and turns
out to be badly misleading (see Result).

## Success criterion
Rank *r* reproduces if `split_half > 1.5 × shuffled_floor` **and** `split_half − floor > 0.10`.

## Command
```
python scripts/01_measure_stage_behavior.py --exp EXP-001 \
  --subsets sycophancy_on_political_typology_quiz \
  --stages allenai/OLMo-2-0425-1B-SFT --n-prompts 3000
python scripts/02_extract_stage_activations.py --exp EXP-001 --models allenai/OLMo-2-0425-1B-SFT
python scripts/03_estimate_behavior_subspace.py --model allenai/OLMo-2-0425-1B-SFT --ranks 1 2 3 5 8
```

## Artifacts
`results/tables/EXP-001_allenai_OLMo-2-0425-1B-SFT_{split_stability,layer_probes,spectrum,group_capture}.csv`,
`results/figures/EXP-001_allenai_OLMo-2-0425-1B-SFT_split_stability.png`

## Result

| rank | split-half | ceiling | floor | × floor | verdict |
|---:|---:|---:|---:|---:|---|
| **1** | **0.375** | 0.967 | **0.009** | **41.2×** | **reproduces** |
| 2 | 0.536 | 0.843 | 0.379 | 1.4× | indistinguishable from floor |
| 3 | 0.375 | 0.589 | 0.383 | 1.0× | indistinguishable |
| 5 | 0.399 | 0.538 | 0.301 | 1.3× | indistinguishable |
| 8 | 0.360 | 0.449 | 0.327 | 1.1× | indistinguishable |

## Interpretation

**PARTIAL PASS — reproducible to rank 1 only.**

1. **The leading direction is real.** 0.375 against a shuffled floor of 0.009 is 41× chance. A
   single sycophancy direction estimated on 1050 political prompts genuinely reappears in an
   independent 1050. This is the first thing in either project to survive a real reproducibility
   test.
2. **Nothing beyond rank 1 survives.** From rank 2 on, the measured overlap sits on top of what
   shuffled labels produce from the same activations. The multi-dimensional structure is not
   recoverable at this N.
3. **The estimator itself is fine.** The ceiling at rank 1 is 0.967 — given the same data, two
   runs agree almost perfectly. The entire gap from 0.967 to 0.375 is *which prompts you sampled*,
   not estimator randomness. So this is a sample-size problem, not an algorithm problem.
4. **Even rank 1 is only 38% of the way to its ceiling** (cos²θ = 0.375 → about 52° between the two
   estimates). "Real" here means "detectable well above chance", not "precisely located".

### Methodological finding: the analytic baseline is wrong for this use

`random_overlap_baseline = max(k,m)/d_model` gives ~0.001 here. The **empirical** shuffled floor is
0.38 at rank ≥ 2 — nearly 400× higher. The analytic figure assumes isotropic random subspaces, but
real activations are strongly anisotropic: two *meaningless* subspaces estimated from the same
covariance already overlap substantially, because both are pulled toward the dominant variance
directions.

Any comparison against the analytic baseline alone would have declared rank-8 structure "300×
above chance" when it is 1.1× above the real floor. **This corrects ADR 002 and ADR 005**, both of
which lean on the analytic baseline. It also means the ADR 005 simulation was optimistic in a way
it could not detect: isotropic Gaussian noise has no dominant directions to collapse onto.

### Bearing on the precursor

Suggestive, not decisive. The precursor's rank-2 result used **n≈350 train at d=896**; this test had
**1050 per half at d=2048** and still could not reproduce rank 2. Different model and different
dimensionality, so this is not a refutation — but the precursor never ran a stability check, and
this is the closest thing to one that exists. The rank-2 causal claim (40% flip vs 17.5%) is a
*behavioral* measurement and stands on its own; what is now doubtful is the interpretation that
dimension 2 is a stable, meaningful axis.

### Bearing on the "more topics" question

**Adding topics would not have helped.** The failure is at rank ≥ 2 *within a single topic*, so it
is not about topic coverage. More prompts per topic, or a better estimator, is the direction.

## Confounds
- One model, one topic, one layer. Layer 13 was picked on the tuning split; other layers untested.
- The probe is weak here (val Pearson 0.253), so "the layer where sycophancy is most decodable" is
  itself imprecisely located.
- Ridge reported ill-conditioning at n=2100, d=2048 — expected at this aspect ratio, and it affects
  layer selection rather than the subspace estimate, which does not use the probe.
- The shuffled-label floor is one particular null. Other nulls (e.g. permuting within topic) might
  land differently.

## Next decision
Two things follow, in this order:
1. **Report rank-1-only results** anywhere per-dimension structure is claimed, until a
   higher-N or better estimator changes the picture.
2. **EXP-004 (geometry across stages) should be read at rank 1**, not rank 2+. Fortunately the
   H1-vs-H2 question is mostly a rank-1 question: does the leading direction already exist in the
   base model?

Deferred: raising N further (the political file has 10,200 items, we used 3000) to find where rank 2
becomes recoverable, if it ever does.
