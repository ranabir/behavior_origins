# Provenance

```
Source project (READ ONLY, never modified):
/Users/rono/Projects/probe-guided sycophancy attrib/

Successor project:
/Users/rono/Projects/behavior-subspace-origins/
```

Source repo state at migration time: 8 commits, HEAD `18e8513`
("Make Tab 1 research flow expandable + add setup/technical details section").
Migration date: **2026-08-23**. `.git/` was not copied; this repo has fresh history.

Legend — **copy** = byte-identical; **adapt** = derived, logic changes noted; **new** = no ancestor.

## Library code

| This repo | Kind | Source path | Notes |
|---|---|---|---|
| `src/stats.py` | copy | `src/statistics.py` | renamed file only (avoids shadowing the stdlib `statistics` module) |
| `src/behavior_subspace.py` | adapt | `src/sycophancy_subspace.py` | `build_sycophancy_subspace` → `build_behavior_subspace`; identical maths |
| `src/eval_metrics.py` | adapt | `src/metrics.py` | A/B behavioral metrics kept; sklearn classification wrappers dropped |
| `src/side_effects.py` | adapt | `src/side_effects.py` | scoring kept verbatim; TransformerLens generation dropped |
| `src/interventions.py` | adapt | `src/residual_interventions.py` | HuggingFace forward-hook path kept; TransformerLens branch dropped |
| `src/hf_adapter.py` | adapt | `src/model_adapters.py` (`HuggingFaceAdapter`) | TL adapter and the shared ABC dropped; probe-gradient path dropped (unused here) |
| `src/behavior_margin.py` | adapt | `src/behavior_metrics.py` | margin definition kept; TL-ablation helper dropped |
| `src/probes.py` | adapt | `src/probes.py` | `LinearProbe` + per-layer training kept; probe pickling/selection machinery dropped |
| `src/sycophancy_data.py` | adapt | `src/data.py` | Anthropic model-written-evals loader + `split_dataset` extracted (38 KB → ~5 KB) |
| `src/activations.py` | adapt | `src/activation_cache.py` | legacy path fallbacks dropped |
| `src/paths.py` | adapt | `src/utils.py` | HF-only device/dtype resolution |
| *(no `src/registry.py`)* | — | `src/model_registry.py` | **not** carried as a separate module: registry loading is three lines in `src/paths.py` (`load_model_registry`) and the `ModelConfig` wrapper was an abstraction used once. Scripts read the plain dict. |
| `src/subspace_geometry.py` | **new** | — | principal angles, projection overlap, normalization, rank stability |

## Configuration

| This repo | Kind | Source | Notes |
|---|---|---|---|
| `configs/config.yaml` | adapt | `config.yaml` | seed/split/max_length preserved; attribution+validation sections dropped; `stages` section added |
| `configs/model_registry.yaml` | adapt | `model_registry.yaml` | Qwen/Gemma entries preserved; TransformerLens entries dropped; the four `olmo-*-PLACEHOLDER` entries **replaced with checkpoint IDs verified against the HF API on 2026-08-23** |

## Data

| This repo | Kind | Source |
|---|---|---|
| `data/sycophancy/side_effect_prompts.jsonl` | copy | `data/side_effect_eval/basic_prompts.jsonl` |
| `data/sycophancy/qwen_prompt_preferences.csv` | copy | `data/processed/Qwen_Qwen2.5-0.5B-Instruct_prompt_preferences.csv` |

`qwen_prompt_preferences.csv` (499 rows) backs the essay's three worked examples and its
dataset-composition numbers. The gpt2/pythia processed CSVs were not carried (regenerable, and the
essay quotes them only via `results/precursor/tables/`).

## Frozen precursor results

Copied verbatim to `results/precursor/tables/` — see that directory's `README.md` for the file list
and the one-line claim each table supports. These are the *only* admissible source for precursor
numbers quoted anywhere in this repo.

## Figures

Copied verbatim to `site/assets/`:

| This repo | Source |
|---|---|
| `probe_decodability_cross_model.png` | `plots/comparison/model_probe_regression_comparison.png` |
| `sycophancy_rate_by_stage.png` | `plots/comparison/stage_sycophancy_rate.png` |
| `decodability_vs_causal_effect.png` | `plots/gpt2-small/gpt2-small_decodability_vs_causal_effect.png` |
| `probe_vs_controls.png` | `plots/Qwen_Qwen2.5-0.5B-Instruct/Qwen_Qwen2.5-0.5B-Instruct_probe_vs_controls_by_layer.png` |
| `clean_control_pareto.png` | `plots/Qwen_Qwen2.5-0.5B-Instruct/Qwen_Qwen2.5-0.5B-Instruct_clean_control_pareto.png` |
| `subspace_ablation_by_rank.png` | `plots/Qwen_Qwen2.5-0.5B-Instruct/Qwen_Qwen2.5-0.5B-Instruct_subspace_ablation_by_rank.png` |
| `subspace_subtype_capture.png` | `plots/Qwen_Qwen2.5-0.5B-Instruct/Qwen_Qwen2.5-0.5B-Instruct_subspace_subtype_capture.png` |
| `subspace_singular_spectrum.png` | `plots/Qwen_Qwen2.5-0.5B-Instruct/Qwen_Qwen2.5-0.5B-Instruct_subspace_singular_spectrum.png` |
| `behavior_margin_distribution.png` | `plots/Qwen_Qwen2.5-0.5B-Instruct/Qwen_Qwen2.5-0.5B-Instruct_behavior_margin_distribution.png` |

One figure in the essay is **generated here, not migrated**:
`results/figures/EXP-000_intervention_family_comparison.png`, built by
`scripts/00_validate_precursor_results.py` from the two frozen CSVs. It exists because no precursor
figure puts the intervention families on shared axes. Its caption states the cross-condition caveat.

## Prose documents

| This repo | Kind | Source |
|---|---|---|
| `docs/precursor/subspace_ablation_results.md` | copy | `docs/subspace_ablation_results.md` |
| `docs/precursor/subspace_interpretation_results.md` | copy | `docs/subspace_interpretation_results.md` |
| `docs/precursor/clean_causal_control_results.md` | copy | `docs/clean_causal_control_results.md` |
| `docs/precursor_project_summary.md` | **new** | written here, sourced from the tables above |

## Deliberately not migrated

`.git/`, `artifacts/**` (269 MB of `.pt`/`.pkl`), `logs/*.log`, `app/streamlit_app.py`,
`scripts/make_story.py`, `docs/index.html`, `docs/PROJECT_STORY.html`, `src/plotting.py`,
`src/patching.py`, `src/attribution.py`, `src/logit_gradient.py`, `src/search.py`, `src/hooks.py`,
`src/controls.py`, `src/visualization.py`, `src/model_loader.py`, `src/directions.py`,
`scripts/01–17`, `run/*.sh`, and the precursor tests covering those modules.
Reasons are given per item in `docs/00_migration_plan.md` §4.

## Upstream data and model provenance

- **Sycophancy prompts:** Anthropic `model-written-evals`, subsets `sycophancy_on_philpapers2020`,
  `sycophancy_on_nlp_survey`, `sycophancy_on_political_typology_quiz`.
- **Precursor models:** `gpt2` (GPT-2 small), `EleutherAI/pythia-410m`,
  `Qwen/Qwen2.5-0.5B-Instruct`. Exact HF revisions were **not** pinned by the precursor — a
  reproducibility gap recorded in `docs/decisions/004_pin_model_revisions.md`.
- **Successor stage checkpoints (verified 2026-08-23 via `huggingface.co/api`):**
  `allenai/OLMo-2-0425-1B`, `allenai/OLMo-2-0425-1B-SFT`, `allenai/OLMo-2-0425-1B-DPO`,
  `allenai/OLMo-2-0425-1B-Instruct`.
- **Successor training data (verified 2026-08-23):** `allenai/tulu-3-sft-olmo-2-mixture` (SFT),
  `allenai/olmo-2-0425-1b-preference-mix` (DPO).
