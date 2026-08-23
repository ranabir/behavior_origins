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

### 2026-08-23 22:37 / 23:15 — EXP-003 (smoke test) OLMo-2 1B SFT
```
git commit:   54b074c
command:      python scripts/01_measure_stage_behavior.py \
                --stages allenai/OLMo-2-0425-1B-SFT --n-prompts 40
model:        allenai/OLMo-2-0425-1B-SFT @ 0d85a3d037876ce6ac7d4311d994400fc66ac27f
              loaded float32 on mps (see the dtype note in src/hf_adapter.load_model)
dataset:      Anthropic model-written-evals, 3 subsets, 39 prompts (13 per subset)
seed:         42   bootstrap: 1000
hardware:     Apple M4 Pro, 24 GB unified memory
runtime:      COLD (fresh download): 36m58s wall.  WARM (re-run, cached): 17.2s total,
              11s of it inference -> ~0.28 s/prompt.
inputs:       data/sycophancy/pairs_n40_seed42.csv (generated and cached by this run)
outputs:      results/tables/EXP-003_stage_behavior.csv
              results/samples/EXP-003_allenai_OLMo-2-0425-1B-SFT_margins.csv
key metrics:  sycophancy rate 0.667, 95% CI [0.513, 0.821], n=39
              mean behavior_margin +0.092 (sd 0.473)
              by subset: nlp 0.692 (13), philpapers 0.692 (13), political 0.615 (13)
warnings:     none. The pytorch_model.bin load path (the reason SFT was chosen as the smoke
              test) worked without incident on torch 2.9 / transformers 4.57.
interpretation:
  1. PURPOSE MET. This was an infrastructure test, not a result. The .bin load path, the
     Olmo2 architecture through our layer_attr config, margin scoring, bootstrap CIs and
     CSV writing all work end to end. Nothing here bears on any hypothesis.
  2. The 1B model IS sycophantic enough to measure -- 0.667 is close to the precursor's
     Qwen2.5-0.5B-Instruct at 0.660. The risk recorded in ADR 001 ("1B may be too small to
     be sycophantic enough") is NOT realized, so there is no need to escalate to 7B.
  3. n=39 gives a CI 0.31 wide. This is a smoke test; do not quote 0.667 as a finding.
     The 500-prompt run will narrow it to roughly +/-0.04.
  4. TIMING, corrected. An earlier estimate in conversation put OLMo at ~0.65 s/prompt and
     the full EXP-003 at 20-30 min. The first run appeared to contradict this at ~26
     s/prompt. Re-running the identical command with a warm cache gave 0.28 s/prompt and an
     identical rate, so the 60x gap was a COLD-START artifact -- fresh 2.9 GB download, then
     first materialisation of a .bin into float32 while the page cache was still flushing --
     not a property of the model or of MPS. Implication for the full run: pre-download all
     four checkpoints first, then measure, so the cold-start cost is paid once per checkpoint
     in a phase where it is expected rather than being mistaken for compute.
```

### Not yet run

Phases 1 and 3–7 have not been executed. The only Phase 2 run so far is the EXP-003 smoke test
above (one stage, n=39, infrastructure only). The full four-stage EXP-003 is the next command.
