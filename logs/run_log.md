# Run log

Human-readable traceability for every non-trivial run. Machine-readable results live in
`results/`; this file is for "what was actually executed, when, and what came out".

Append a block per run. Never edit a past entry — append a correction instead.

## Template

```
### YYYY-MM-DD HH:MM — EXP-XXX <short title>
git commit:   <sha>
command:      <exact command>
model:        <repo id> @ <revision>
dataset:      <name/version, N>
seed:         <n>
hardware:     <device, if relevant>
runtime:      <wall clock, if available>
inputs:       <artifact paths consumed>
outputs:      <artifact paths produced>
key metrics:  <numbers with N and CI>
warnings:     <anything the run printed that matters>
interpretation: <one or two sentences; nulls stated as nulls>
```

---

### 2026-08-23 — EXP-000 Precursor result validation
```
git commit:   (initial import; pre-commit)
command:      python scripts/00_validate_precursor_results.py
model:        none — table arithmetic only
dataset:      results/precursor/tables/*.csv (16 tables);
              data/sycophancy/qwen_prompt_preferences.csv (n=499)
seed:         n/a
runtime:      ~1 s
inputs:       results/precursor/tables/, data/sycophancy/qwen_prompt_preferences.csv
outputs:      results/figures/EXP-000_intervention_family_comparison.png
              site/assets/EXP-000_intervention_family_comparison.png
key metrics:  75/75 claims verified (first run: 73/75)
warnings:     two claims FAILED on the first run and were corrected to match the tables:
              (a) "Qwen has 10 layers with negative test Pearson" -> the table says 8 of 24;
              (b) "every layerwise margin-delta CI straddles zero" -> true for Pythia (24/24),
                  but 2 of 12 GPT-2 layers exclude zero, and both point the wrong way
                  (patching made the model MORE sycophantic).
interpretation: Every precursor number quoted in site/index.html and
              docs/precursor_project_summary.md now traces to a frozen CSV. This verifies
              transcription fidelity only — it says nothing about whether the precursor's
              experiments were sound. Their limitations stand (docs/00_migration_plan.md §6).
```

### 2026-08-23 — Repository migration and site build
```
git commit:   (initial import; pre-commit)
command:      (manual migration — see docs/00_migration_plan.md)
runtime:      n/a
inputs:       /Users/rono/Projects/probe-guided sycophancy attrib/  (READ ONLY, unmodified)
outputs:      13 src/ modules, 5 scripts/, 4 tests/, site/ (essay + 10 assets),
              16 frozen precursor tables, 2 data files, 3 precursor docs
key metrics:  pytest 73 passed; site validated at 320/390/414/768/1024 px with no
              horizontal overflow; 10/10 images resolve
warnings:     source repo verified unmodified via `git status --porcelain` (the single untracked
              file, docs/PROJECT_STORY.html, predates this session).
interpretation: Part A complete. Phase 1/2 scripts are scaffolds — none has been run against a
              model, and results/tables/ is empty apart from the EXP-000 figure.
```

### Not yet run

Nothing in Phases 1–7 has been executed. `results/tables/` contains no experimental results.
The next command is in `docs/current_status.md`.
