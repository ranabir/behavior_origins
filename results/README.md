# Results

Every number this project reports lives here as a machine-readable table. Figures are drawn *from*
these tables — never from hard-coded values (see `CLAUDE.md`, Scientific rigor).

## Layout

| Path | What |
|---|---|
| `precursor/tables/` | **Frozen.** The previous project's final results, copied verbatim. Treat as immutable. |
| `tables/` | This project's results. `EXP-XXX_<description>.csv`. |
| `figures/` | `EXP-XXX_<description>.png`. Each regenerates from a table in `tables/` or `precursor/tables/`. |
| `samples/` | Per-example raw rows, written *before* any aggregate. `EXP-XXX_<model>_<what>.csv`. |

## Conventions

- One row per unit of observation; every row carries its `experiment`, `seed`, and `n`.
- Rates carry their bootstrap CI columns (`*_ci_low`, `*_ci_high`) and `n_bootstrap`.
- Model identity is `model_name` **plus** `revision`. `revision = "UNPINNED"` marks a
  reproducibility gap (ADR 004) — such rows are exploratory.
- Nulls are recorded as nulls. A table is not edited to remove a result that did not work.

## Current contents

### `precursor/tables/` — 16 frozen tables

| File | Supports |
|---|---|
| `Qwen_..._subspace_ablation.csv` | rank × layer-band → targeted flip, side-effect, CI (n=60) |
| `Qwen_..._subspace_interpretation.csv` | captured energy per topic × rank |
| `Qwen_..._subspace_singular_spectrum.csv` | relative energy per SVD dimension |
| `Qwen_..._subspace_subtype_cosine.csv` | topic direction vs basis vector cosines |
| `Qwen_..._clean_causal_control.csv` | the four single-direction families (n=20) |
| `gpt2-small_clean_causal_control.csv` | the same on a base model |
| `{gpt2,pythia,Qwen}_..._layer_probe_metrics.csv` | per-layer probe train/val/test metrics |
| `{gpt2,pythia}_layerwise_decodability_causal_sweep.csv` | decodability vs patching effect + CIs (n=30) |
| `{gpt2,pythia,Qwen}_control_probe_metrics.csv` | random-label / surface-feature / topic controls |
| `stage_comparison_summary.csv` | sycophancy rate and best probe by model/stage |
| `gpt2-small_side_effect_eval.csv` | side-effect components for the steering baseline |

Provenance: `docs/00_provenance.md`. Known limitations: `docs/00_migration_plan.md` §6.
Verify with `python scripts/00_validate_precursor_results.py`.

### `figures/`

| File | Question it answers | Built by |
|---|---|---|
| `EXP-000_intervention_family_comparison.png` | Which intervention family gives the most control per unit of collateral damage? | `scripts/00_validate_precursor_results.py` |

### `tables/`, `samples/`

Empty. Populated by `scripts/01`–`04` once a Phase 2 run happens.
