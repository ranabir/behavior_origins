# Behavioral Subspace Origins

**How do behavioral subspaces arise through training, and which training data creates or amplifies
their individual dimensions?**

Sycophancy is the first case study. The chain this project is trying to establish:

```
training example / subset  →  training stage  →  behavioral subspace component  →  model behavior
```

---

## Current status

Part A (preserving and presenting the precursor result) is **done**. Part B (the new research
programme) is **planned, with Phases 1–2 scaffolded and nothing run**.

`results/tables/` contains no experimental results yet. No model has been loaded by any script in
this repository.

## Completed precursor result — established, not hypothesis

From *Probe-Guided Attribution & Control of Sycophancy in Language Models*
(`/Users/rono/Projects/probe-guided sycophancy attrib/`, read only). Full essay:
**[`site/index.html`](site/index.html)**. Summary: [`docs/precursor_project_summary.md`](docs/precursor_project_summary.md).

> On Qwen2.5-0.5B-Instruct, ablating a **rank-2** behavioral subspace flips **40.0%** of sycophantic
> answers to honest at a side-effect score of **0.032** (n=60) — versus **17.5%** at 0.004 for a
> single direction, and 57.1% at 0.42–0.71 for additive steering. Dimension 1 carries *political*
> sycophancy, dimension 2 carries *NLP*, and philosophy stays outside the subspace at every rank
> measured.

Also established: sycophancy is probe-readable with a depth profile replicating across GPT-2 and
Pythia (peak test r = 0.52, 0.61); and single-layer mean-ablation patching produced **zero** answer
flips at every layer of both base models — a null, reported as one.

Every precursor number quoted anywhere in this repo is checked against
`results/precursor/tables/` by `scripts/00_validate_precursor_results.py` (75 checks).

## New hypotheses — under investigation, nothing established

| | Hypothesis | Key prediction |
|---|---|---|
| **H1** | The directions already exist in the base model; post-training changes their strength and routing | high cross-stage overlap **with** rising expression |
| **H2** | Some directions are genuinely created by post-training | rotation, new dimensions, low overlap |
| **H3** | Different training subsets selectively affect different subspace dimensions | per-dimension attribution scores are not one common factor |
| **H4** | Some dimensions correspond to distinct social strategies (deference, approval-seeking, …) | a testable interpretation, **not** an assumption |

Full statement, predictions and falsifiers: [`docs/research_plan.md`](docs/research_plan.md).

## Repository structure

```
CLAUDE.md                 engineering + scientific philosophy — read this first
configs/                  config.yaml, model_registry.yaml (verified OLMo-2 checkpoints)
site/                     the precursor essay: index.html, styles.css, assets/  (no JavaScript)
data/                     sycophancy prompts + side-effect prompts
src/                      13 library modules — provenance in docs/00_provenance.md
scripts/                  00_validate… 01_measure… 02_extract… 03_estimate… 04_compare…
tests/                    73 tests over the scientific utilities
results/precursor/tables/ frozen precursor results — immutable, the source of every quoted number
results/{tables,figures,samples}/   this project's output
logs/                     run_log.md, site_build_log.md
docs/                     migration, provenance, research plan, literature/, experiments/, decisions/
```

## Reproduce the essay

```bash
python scripts/00_validate_precursor_results.py    # 75/75 checks + rebuilds the one new figure
python -m http.server 8000                          # then open http://localhost:8000/site/
```

## Setup

```bash
pip install -r requirements.txt
pytest                                              # 73 tests, ~1 s, no model required
```

## Current experiment

None running. The next one is **EXP-003**: does the sycophancy rate change across the OLMo-2 1B
training stages at all? This is the Phase 2 gate — if the behavior is flat from base to RLVR, the
data-attribution programme does not start.

```bash
python scripts/01_measure_stage_behavior.py --dry-run   # resolve the registry, load nothing
```

## Research roadmap

| Phase | Question | Status |
|---|---|---|
| 0 | Literature and novelty map | template only — **gates Phases 3–6** |
| 1 | Is the subspace real? (split / dataset / model robustness) | scaffolded (`scripts/03`) |
| 2 | Does it change across OLMo-2 training stages? | scaffolded (`scripts/01`, `02`, `04`) |
| 2-gate | Is any stage transition worth explaining? | — |
| 3 | Cheap per-dimension data attribution | not started |
| 4 | Stronger influence approximation | not started, **gated** (ADR 003) |
| 5 | Causal retraining validation | not started |
| 6 | Selective lesion (the double dissociation) | not started |
| 7 | Persona interpretation | not started |
| later | 3–4 additional behaviors | documented only — **do not implement** |

## Key results

| Result | Source | Status |
|---|---|---|
| rank-2 subspace: 40.0% flip @ 0.032 side-effect (n=60) | `results/precursor/tables/Qwen_..._subspace_ablation.csv` | **precursor** |
| single direction: 17.5% flip @ 0.004 (n=60) | same | **precursor** |
| additive steering: 57.1% flip @ 0.42–0.71 (n=20) | `..._clean_causal_control.csv` | **precursor** |
| probe peak test r = 0.518 / 0.611 (n=299) | `..._layer_probe_metrics.csv` | **precursor** |
| layerwise patching: 0.0 flips at every layer (n=30) | `..._layerwise_decodability_causal_sweep.csv` | **precursor (null)** |
| anything about training stages | — | **not yet measured here** |

## Limitations

Precursor limitations carried forward (`docs/00_migration_plan.md` §6): every intervention number
comes from 20–60 test prompts on one model; the flip rate is **not** monotone in rank; the
`behavior_margin_delta` CIs mostly include zero; topic and prompt length decode *better* than
sycophancy does; the intervention families were not measured under matched layers or matched N; the
base-vs-instruct comparison spans model families; model revisions were not pinned.

This project's own limitations: it has produced no experimental results yet, and the novelty claim
in `docs/literature/novelty_map.md` is an explicitly unverified hypothesis.

## License

MIT (inherited from the precursor project).
