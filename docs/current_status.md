# Current status

**As of 2026-08-23.** Part A (preserve and present the precursor result) is complete. Part B (the
successor research programme) is planned, with Phases 1–2 scaffolded and **nothing run against a
model**.

---

## 1. Repository migration

Source: `/Users/rono/Projects/probe-guided sycophancy attrib/` — **verified unmodified**
(`git status --porcelain` clean apart from `docs/PROJECT_STORY.html`, which was already untracked
before this work began). Full detail: `docs/00_migration_plan.md`, `docs/00_provenance.md`.

### Reused

| What | Count | Kind |
|---|---:|---|
| Library modules | 11 of 24 | 1 verbatim (`stats.py`), 10 adapted |
| Frozen result tables | 16 | verbatim → `results/precursor/tables/` |
| Figures | 9 | verbatim → `site/assets/` |
| Data files | 2 | verbatim (side-effect prompts, Qwen prompt preferences) |
| Prose documents | 3 | verbatim → `docs/precursor/` |

**New code with no precursor ancestor:** `src/subspace_geometry.py` (principal angles, projection
overlap, orthonormalization, effective rank) — the Phase 1/2 measurement layer.

### Deliberately excluded

`.git/`; `artifacts/**` (269 MB of `.pt`/`.pkl`); raw `*.log` files; `app/streamlit_app.py` (no
dashboard is justified); `scripts/make_story.py` (46 KB — it generates the tabbed HTML we replaced);
`docs/index.html` + `docs/PROJECT_STORY.html` (2.3 MB of base64-inlined figures); `src/plotting.py`
(48.9 KB, precursor-specific); `src/patching.py`, `attribution.py`, `logit_gradient.py`, `search.py`
(layer-attribution machinery whose result was null — this project attributes to *training data*, not
layers); the TransformerLens adapter and with it the `transformer_lens` dependency; precursor
scripts 01–17 and the tests covering non-migrated modules.

Repo size: ~1.6 MB. No model weights, no caches, no binaries beyond 10 PNGs.

## 2. Blog

**Location:** `site/index.html` (+ `styles.css`, `assets/`). Run:

```bash
python -m http.server 8000     # then http://localhost:8000/site/
```

**What changed from the precursor's report:** tabs → one linear column; 9 base64-inlined images →
10 asset files; Google Fonts → a system serif stack; **JavaScript: 2 blocks → 0**. Full comparison
and the 11-point validation record: `logs/site_build_log.md`.

**Figures (10):** nine precursor originals, plus one generated here
(`EXP-000_intervention_family_comparison.png`) because no precursor figure put the intervention
families on shared axes — its caption states that the families were measured at different layer
bands and different N.

**Validation:** all 10 images resolve and carry alt text; served over HTTP; **no horizontal overflow
at 320 / 390 / 414 / 768 / 1024 px** (measured in-page, not eyeballed); equations and both tables
render correctly at desktop and phone widths. Two real defects were found and fixed (collapsed
equation line breaks; unbreakable filenames in `<code>`).

## 3. Preserved scientific findings

All from `results/precursor/tables/`, all re-checked by
`python scripts/00_validate_precursor_results.py` — **75/75 claims verified**.

| Finding | Value | N |
|---|---|---:|
| Rank-2 subspace ablation (Qwen, layers [2,3,4]) | 40.0% targeted flip @ 0.032 side-effect | 60 |
| Single direction (rank 1), same setup | 17.5% @ 0.004 | 60 |
| Flip is **not** monotone in rank | rank 5 falls back to 17.5% while side-effect climbs | 60 |
| Additive steering (layers [4,5,6]) | 57.1% @ 0.42–0.71 | 20 |
| Projection ablation, same setup | 7.1% @ 0.016 | 20 |
| Probe peak test Pearson | 0.518 (GPT-2 L8) / 0.611 (Pythia L16) / 0.307 (Qwen L3) | 299/299/499 |
| Layerwise patching | **0.0 answer flips at every layer of both base models** | 30 |
| Topic capture at rank 1 → 2 | political 0.351→0.542; NLP 0.004→0.550; philosophy 0.091→0.094 | — |
| Singular spectrum | 7 of 8 dims needed for 90% energy | — |
| Controls | topic 0.674 > sycophancy 0.518 > random-label floor 0.246 | — |

**On the first run, 2 of my 75 claims were wrong** and were corrected to match the tables (Qwen has
8 negative-Pearson layers, not 10; 2 GPT-2 layers *do* have CIs excluding zero, both pointing the
wrong way). That is the mechanism working.

## 4. New research programme

**Question:** how do behavioral subspaces arise through training, and which training data creates or
amplifies their individual dimensions? Chain: `training example → stage → subspace component →
behavior`. Case study: sycophancy.

**Hypotheses:** H1 pre-existing geometry / persona selection · H2 training-created geometry ·
H3 dimension-specific data attribution · H4 persona structure (a testable interpretation, not an
assumption). Predictions and falsifiers: `docs/research_plan.md`.

**Next experiment:** EXP-003 — does the sycophancy rate change across the OLMo-2 1B stages at all?
This is the Phase 2 gate.

**Checkpoints verified against the HF API (2026-08-23), not assumed:** `allenai/OLMo-2-0425-1B`,
`-SFT`, `-DPO`, `-Instruct` (16 layers, d_model 2048), with training mixtures
`allenai/tulu-3-sft-olmo-2-mixture` and `allenai/olmo-2-0425-1b-preference-mix`. The precursor's four
`TODO_OLMO_*_ID` placeholders are gone.

## 5. Implementation status

**Done**
- Migration + provenance documents; `CLAUDE.md`.
- 11 migrated library modules + `src/subspace_geometry.py` (new) = 12 in `src/`.
- Linear research essay, built and validated.
- `scripts/00_validate_precursor_results.py` — 75 checks, passing.
- 73 tests passing (~1 s, no model needed): subspace geometry against analytically known cases,
  subspace estimation, bootstrap CI coverage, split disjointness/stratification, intervention
  metrics, activation serialization.
- Research plan, experiment registry, 5 decision records, run log, site build log.
- Verified registry, config, `.gitignore`, `requirements.txt` (no `transformer_lens`).

**Scaffolded** (runs end-to-end on synthetic activations; never run on a real model)
- `01_measure_stage_behavior.py` · `02_extract_stage_activations.py` ·
  `03_estimate_behavior_subspace.py` · `04_compare_stage_subspaces.py`.
- All support `--dry-run`, resolve the registry without loading weights, and refuse to fabricate
  results when inputs are absent.

**Not started** — Phase 0 literature review (`novelty_map.md` is a template with no papers read);
Phases 3–7; cross-behavior extension.

**Blocked / constrained**
- Phases 3–6 are gated on Phase 0 (ADR 003) and on the Phase 2 gate.
- **ADR 005 — sample size.** A power simulation run while smoke-testing the scaffolds showed the
  bootstrap diff-of-means estimator is noise-dominated at small N in a wide residual stream: at
  n=300, d=2048, split-half overlap is ~2× the chance baseline, which cannot distinguish a real
  rotation from estimator noise. The precursor's own regime (d=896, n≈350) is ~7× baseline at an
  absolute overlap near 0.02. This is a conservative bound — real activations are anisotropic, so
  effective dimensionality is lower — but it must be checked at the real N before any rotation claim.
- Model revisions are `null` throughout (ADR 004); no Phase 2 result may be recorded from an
  unpinned checkpoint.

## 6. Exact next recommended command

```bash
python scripts/01_measure_stage_behavior.py --n-prompts 500
```

Downloads the four OLMo-2 1B checkpoints (~2 GB each, sequentially) and writes
`results/tables/EXP-003_stage_behavior.csv` plus per-prompt margins in `results/samples/`.

**What decides the outcome:** if no consecutive-stage change in sycophancy rate exceeds its
bootstrap CI, the Phase 2 gate fails, and the honest response is to document that as evidence for H1
and *not* start the attribution programme. Add `--dry-run` first to confirm the registry resolves
without downloading anything.

## 7. Open scientific questions

1. **Does the rank-2 subspace survive an independent split?** The precursor never tested this, and
   ADR 005 suggests its N may not have been able to.
2. **Topic or behavior?** Topic decodes better than sycophancy (0.674 vs 0.518). A subspace
   estimated on two topics that transfers to the third would separate these; one that does not
   would collapse the "topic-structured sycophancy" reading into "the probe reads topic".
3. **Why is dimensionality evidence inconsistent?** The spectrum says ~7 effective dimensions; the
   ablation says only 2 do causal work. Variance of the estimator and causal sufficiency are
   different quantities and should stop being quoted as one.
4. **Why does the flip rate fall from rank 2 to rank 5** while side-effect keeps rising? A genuinely
   2-dimensional behavior plus noise fits, but has not been tested against alternatives.
5. **Is the philosophy topic outside the subspace, or just badly estimated?** It is the largest
   subset (172 of 499) yet the least captured (0.215 at rank 8) — which is odd, and unexplained.
6. **Does post-training move this geometry at all?** Entirely unmeasured. This is EXP-003/004.
7. **Does the base model already contain the direction?** The H1/H2 fork; unmeasured.
