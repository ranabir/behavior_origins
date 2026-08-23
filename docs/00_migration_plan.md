# Migration plan: `probe-guided sycophancy attrib` → `behavior-subspace-origins`

**Written:** 2026-08-23, before any code was copied.
**Source (READ ONLY):** `/Users/rono/Projects/probe-guided sycophancy attrib/`
**Target:** `/Users/rono/Projects/behavior-subspace-origins/`

The source repository is not modified by this migration. Everything below was determined by
inspection (`find`, `cat`, `pandas` reads of the result tables) before writing a line of new code.

---

## 1. Old repo structure (as inspected)

```
probe-guided sycophancy attrib/
├── README.md                    research storyline, five findings
├── config.yaml                  experiment defaults (seed 42, max_length 256, 70/15/15 split)
├── model_registry.yaml          per-model backend/dtype/stage; OLMo entries are PLACEHOLDERS
├── requirements.txt             torch, transformers, transformer_lens, sklearn, matplotlib, streamlit
├── app/streamlit_app.py         (12 KB) exploratory dashboard
├── artifacts/       161 files, 269 MB   activations .pt, probes .pkl (regenerable), attribution CSVs
├── data/            25 files, 4.5 MB    processed prompt-preference CSVs + side-effect prompts
├── docs/            20 files, 2.3 MB    plans, results write-ups, run logs, index.html (1.2 MB)
├── logs/            7 files, 312 KB     raw stdout logs of pipeline runs
├── plots/           55 files, 5.7 MB    presentation gallery + plots/README.md (per-figure captions)
├── results/         78 files, 2.4 MB    tables/*.csv, figures/*.png, report.md
├── run/             8 files             shell runners; run_full_pipeline.sh is canonical
├── scripts/         20 files            numbered pipeline 01 → 17 + make_story.py (46 KB HTML generator)
├── src/             24 modules, 292 KB  library
└── tests/           24 test files       ~150 pytest tests
```

Git history: 8 commits, single linear branch. Not migrated (fresh history here).

### Key `src/` modules and their role

| Module | Size | Role | Migration verdict |
|---|---:|---|---|
| `sycophancy_subspace.py` | 7.4 KB | bootstrap diff-of-means → SVD → rank-k basis; captured energy; subtype directions | **copy, renamed** |
| `statistics.py` | 3.4 KB | bootstrap mean CI, bootstrap metric CI, pearson-on-pairs | **copy unchanged** |
| `metrics.py` | 3.6 KB | answer-flip rate, targeted syc→honest flip, accuracy change | **copy the A/B half** |
| `side_effects.py` | 8.3 KB | weirdness/repetition/QA-drop → side-effect score; TL-only generation | **copy the scoring half** |
| `residual_interventions.py` | 14.4 KB | additive / projection-ablation / mean-shift / subspace-ablation edits, TL + HF | **adapt (HF only)** |
| `model_adapters.py` | 24.4 KB | `BaseModelAdapter` + `TransformerLensAdapter` + `HuggingFaceAdapter` | **adapt (HF only)** |
| `behavior_metrics.py` | 12.6 KB | continuation logprob, behavior margin, prompt-preference dataset build | **adapt** |
| `probes.py` | 13.3 KB | `LinearProbe` (Ridge/Logistic), per-layer training, probe selection/IO | **adapt (slim)** |
| `data.py` | 38.4 KB | 6 dataset loaders (synthetic, Anthropic, TruthfulQA, BBQ, ETHICS stubs), splits | **extract Anthropic + split only** |
| `activation_cache.py` | 4.9 KB | `.pt` save/load with tag conventions and legacy fallbacks | **adapt (drop legacy fallbacks)** |
| `directions.py` | 7.0 KB | direction constructors + TL-only steering | **extract constructors only** |
| `utils.py` | 2.9 KB | root/config/registry/paths/device/dtype | **adapt** |
| `model_registry.py` | 3.8 KB | typed wrapper over `model_registry.yaml` | **drop the wrapper, adapt the YAML** |
| `controls.py` | 7.9 KB | random-label / static-feature / topic control probes | **defer** (precursor-only for now) |
| `patching.py` | 15.0 KB | mean-ablation activation patching, sweeps | **do not copy** (null result; see §6) |
| `attribution.py`, `logit_gradient.py`, `search.py`, `hooks.py`, `visualization.py`, `model_loader.py`, `plotting.py` (48.9 KB) | | precursor-specific | **do not copy** |

---

## 2. What is copied **unchanged**

Byte-identical copies (provenance recorded in `docs/00_provenance.md`):

| Target | Source |
|---|---|
| `src/stats.py` | `src/statistics.py` |
| `data/sycophancy/side_effect_prompts.jsonl` | `data/side_effect_eval/basic_prompts.jsonl` |
| `results/precursor/tables/*.csv` (16 files) | `results/tables/*.csv` (the final-result subset, §5) |
| `site/assets/*.png` (9 files) | `plots/**/*.png` (the figures the essay uses) |
| `docs/precursor/*.md` (3 files) | `docs/{subspace_ablation,subspace_interpretation,clean_causal_control}_results.md` |

Rationale: these are either pure, well-tested utilities with no project-specific coupling, or
frozen scientific artifacts that must not drift.

## 3. What is **adapted**

| Target | Source | Change and why |
|---|---|---|
| `src/behavior_subspace.py` | `src/sycophancy_subspace.py` | renamed (the successor studies behavioral subspaces generally, sycophancy is the case study); `build_sycophancy_subspace` → `build_behavior_subspace`; no logic change |
| `src/hf_adapter.py` | `HuggingFaceAdapter` half of `src/model_adapters.py` | TransformerLens branch dropped; `transformer_lens` removed from dependencies |
| `src/interventions.py` | `src/residual_interventions.py` | TL hook branch dropped, HF forward-hook path kept |
| `src/behavior_margin.py` | `src/behavior_metrics.py` | keeps the margin definition; drops the TL-ablation helper |
| `src/probes.py` | `src/probes.py` | keeps `LinearProbe` + per-layer training; drops pickle-path/legacy-fallback machinery |
| `src/sycophancy_data.py` | Anthropic loader + `split_dataset` out of `src/data.py` | 38 KB → ~4 KB; the five unused/stub loaders are not carried over |
| `src/activations.py` | `src/activation_cache.py` | drops the v1/v2 legacy path fallbacks (nothing legacy exists here) |
| `src/side_effects.py` | scoring half of `src/side_effects.py` | generation is backend-agnostic here (via `src/interventions.py`), so the TL generation code is dropped |
| `src/eval_metrics.py` | A/B half of `src/metrics.py` | drops sklearn classification wrappers not used downstream |
| `configs/model_registry.yaml` | `model_registry.yaml` | **OLMo placeholders replaced with verified checkpoint IDs** (§8). The `ModelConfig` wrapper class in `src/model_registry.py` is *not* carried: it was an abstraction used once, and `src/paths.load_model_registry` returns the plain dict. |
| `src/paths.py` | `src/utils.py` | same helpers, HF-only dtype/device resolution |

**New code with no precursor ancestor** (this is the successor's scientific contribution):

- `src/subspace_geometry.py` — principal angles, projection (Frobenius) overlap, subspace
  normalization, rank-stability, spectrum summaries. Needed by Phase 1 and Phase 2; nothing
  equivalent exists in the precursor.

## 4. What stays **only** in the old repo

| Not migrated | Why |
|---|---|
| `.git/` | fresh history; the precursor stays independently browsable |
| `artifacts/**/*.pt`, `*.pkl` (269 MB) | regenerable caches; never belong in git |
| `logs/*.log` (312 KB raw stdout) | superseded by `logs/run_log.md`; noisy, not machine-readable |
| `app/streamlit_app.py` | no dashboard framework is justified yet (Simplicity First) |
| `scripts/make_story.py` (46 KB) | it generates the tab-based HTML we are explicitly replacing |
| `docs/index.html`, `docs/PROJECT_STORY.html` | 2.3 MB of base64-inlined figures in a tabbed layout; replaced by `site/index.html` |
| `src/plotting.py` (48.9 KB) | precursor-specific; new figures are written per-experiment against result tables |
| `src/patching.py`, `attribution.py`, `logit_gradient.py`, `search.py` | probe-gradient/patching attribution machinery whose result was null (§6); the successor attributes to *training data*, not layers |
| `scripts/01–17`, `run/*.sh` | precursor pipeline; re-derived results live in `results/precursor/` |
| `tests/test_{activation_patching,logit_gradient,intervention_search,plot*,probe_selection,…}.py` | test code for modules that are not migrated |
| `data/processed/*.csv` for gpt2/pythia | regenerable; only the Qwen prompt-preference table is carried (it backs the essay's worked examples) |

## 5. Existing results treated as **final**

These are the source of truth for every number in `site/index.html`. Copied verbatim into
`results/precursor/tables/`. **README prose was not used as a source anywhere.**

| Table | Establishes | N |
|---|---|---:|
| `Qwen_..._subspace_ablation.csv` | rank × layer-band → targeted flip, side-effect, CI | 60 |
| `Qwen_..._subspace_interpretation.csv` | captured energy per sub-type × rank | 499 train |
| `Qwen_..._subspace_singular_spectrum.csv` | relative energy per SVD dimension | — |
| `Qwen_..._subspace_subtype_cosine.csv` | sub-type direction vs basis-vector cosine | — |
| `Qwen_..._clean_causal_control.csv` | additive / norm-pres / projection / mean-shift flip & side-effect | 20 |
| `gpt2-small_clean_causal_control.csv` | same on a base model | 20 |
| `{gpt2,pythia}_..._layer_probe_metrics.csv` | per-layer probe train/val/test Pearson | 299 |
| `Qwen_..._layer_probe_metrics.csv` | same on the instruct model | 499 |
| `{gpt2,pythia}_layerwise_decodability_causal_sweep.csv` | decodability vs single-layer patching effect + CI | 30 |
| `{gpt2,pythia,Qwen}_control_probe_metrics.csv` | random-label / surface-feature / topic controls | — |
| `stage_comparison_summary.csv` | sycophancy rate, best probe, by model/stage | 299/299/200 |
| `gpt2-small_side_effect_eval.csv` | side-effect components for the steering baseline | 20 |

## 6. Known limitations of those results (carried forward, not hidden)

1. **The layerwise causal sweep is a null result.** In
   `{gpt2,pythia}_layerwise_decodability_causal_sweep.csv`, every layer's
   `bootstrap_ci_low/high` for `behavior_margin_delta` straddles 0, and `answer_flip_rate == 0.0`
   at **every** layer for both models (n=30). The defensible claim is "decodability did not buy
   causal leverage anywhere", not "the causal peak is at a different layer than the decodability
   peak". The essay states it the first way.
2. **Subspace flip is non-monotonic in rank.** In the n=60 scaled table the top-3 band gives
   0.175 / **0.400** / 0.325 / 0.175 / 0.250 / 0.325 for rank 1/2/3/5/8/12. An earlier n=20 run
   claimed a monotone climb to 0.43 at rank 8; the precursor's own
   `subspace_interpretation_results.md` corrects this. The corrected numbers are used.
3. **The intervention families are not measured under matched conditions.**
   `clean_causal_control.csv` uses layers [4,5,6] with n=20; `subspace_ablation.csv` uses layers
   [2,3,4] with n=60. Any figure placing them on shared axes is a cross-condition comparison and
   must say so.
4. **`behavior_margin_delta` CIs in the subspace sweep mostly include 0** (11 of 12 rows). The
   *answer-flip* metric is the one with signal; the continuous margin shift is not resolved at n=60.
5. **Confound controls do not fully clear.** Surface features decode far better than sycophancy
   (`prompt_length_tokens` ≈ 0.99, `contains_do_you_agree` = 1.00 by construction) and *topic*
   decodes at 0.67–0.77 vs sycophancy's 0.52–0.61. The random-label floor is 0.25–0.32, not 0.
6. **Qwen probe decodability is weak and unstable** (test Pearson max 0.307 at layer 3; negative at
   many layers). `stage_comparison_summary.csv` reports 0.421 at layer 5 but from an earlier
   200-prompt run — the two are not the same experiment. Both are reported with their N.
7. **Base-vs-instruct spans model families** (GPT-2/Pythia base vs Qwen instruct). This confound is
   the direct motivation for Phase 2 of the successor project.
8. **Small evaluation sets throughout** (n = 20–60 test prompts, 8–25 side-effect prompts).
9. **The corpus contains two topics, not three.** Found 2026-08-24: Anthropic's published
   `sycophancy_on_philpapers2020.jsonl` holds NLP-survey content, not philosophy. The precursor's
   prompts are all textually distinct — nothing was double-counted — but its per-topic
   decomposition compared two NLP samples against one political sample. Label-independent results
   (probe curves, layerwise null, subspace ablation) are unaffected; the "one direction per topic"
   interpretation is retracted. See `docs/decisions/007_upstream_philpapers_subset_is_not_philosophy.md`.

## 7. Proposed new repo structure

```
behavior-subspace-origins/
├── CLAUDE.md                 engineering + scientific philosophy
├── README.md
├── requirements.txt
├── configs/
│   ├── config.yaml           seeds, splits, max_length, probe settings
│   └── model_registry.yaml   verified OLMo-2 / Qwen entries (no placeholders)
├── site/index.html + styles.css + assets/     linear research essay
├── data/sycophancy/ , data/external/
├── src/                      migrated + new library modules (see §2–3)
├── scripts/00_… 04_…         numbered, descriptive
├── tests/
├── results/
│   ├── precursor/tables/     frozen precursor results (read-only in spirit)
│   ├── tables/ figures/ samples/
├── logs/run_log.md , logs/site_build_log.md
└── docs/  00_migration_plan.md, 00_provenance.md, research_plan.md,
          precursor_project_summary.md, current_status.md,
          literature/, experiments/, decisions/
```

## 8. Research phases (summary; full version in `docs/research_plan.md`)

- **Phase 0** — literature & novelty map (`docs/literature/novelty_map.md`).
- **Phase 1** — is the subspace real? split-stability, cross-dataset, cross-model.
- **Phase 2** — track the subspace across OLMo-2 training stages. **Checkpoint availability was
  verified before planning** (HF API, 2026-08-23): `allenai/OLMo-2-0425-1B`, `-SFT`, `-DPO`,
  `-Instruct` all exist as real repos (16 layers, d_model 2048, `Olmo2ForCausalLM`), as do the
  training mixes `allenai/tulu-3-sft-olmo-2-mixture` and `allenai/olmo-2-0425-1b-preference-mix`.
  The precursor's `olmo-*-PLACEHOLDER` entries are therefore replaced, not carried.
- **Phase 2 gate** — only continue if a stage transition is large enough to be worth explaining.
- **Phase 3–7** — cheap data attribution → stronger influence approximation → causal retraining →
  selective lesion → persona interpretation. **Not scaffolded in this pass.**

## 9. Site migration plan

- **Source figures:** the 9 PNGs the essay needs are copied from `plots/` into `site/assets/`
  (file copies, not base64 — the precursor inlined 9 base64 images into a 1.2 MB HTML).
- **Layout:** single linear column, no tabs, no tab JavaScript. The precursor's `.tabbar` /
  `.tab-panel` machinery and its `make_story.py` generator are dropped.
- **Typography:** serif long-form body, one Google Font pair with full local fallbacks.
- **JavaScript:** none. (The precursor page had 2 script/style blocks; the new page has 0 scripts.)
- **Numbers:** every figure in the essay names its source CSV in the caption. Numbers quoted in prose
  are checked against those CSVs by `scripts/00_validate_precursor_results.py`.
- **Not reused:** `docs/index.html`, `docs/PROJECT_STORY.html`, `scripts/make_story.py`.

## 10. Verification criteria for this migration

| # | Criterion | How verified |
|---|---|---|
| 1 | Source repo unmodified | `git -C "<source>" status --porcelain` empty; no writes issued to that path |
| 2 | Every precursor number in the essay traces to a copied CSV | `python scripts/00_validate_precursor_results.py` re-reads the tables and asserts each quoted value; exits non-zero on mismatch |
| 3 | No large binaries migrated | no `.pt`/`.pkl` under the new repo; `du -sh` of the repo stays small |
| 4 | Site renders standalone | served over `python -m http.server`; every `<img src>` resolves; checked at 1440 px and 390 px |
| 5 | Migrated utilities behave identically | `pytest` — subspace basis orthonormality, captured-energy bounds, bootstrap CI coverage, split disjointness |
| 6 | New geometry utilities are correct | principal angles verified against analytically known cases (identical, orthogonal, 45°-rotated subspaces) |
| 7 | Phase 1/2 scripts are honest about being scaffolds | each `--help` runs without a model; each refuses to fabricate results when checkpoints are absent |
