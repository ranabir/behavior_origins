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

### 2026-08-24 00:09 — EXP-003 (full) OLMo-2 1B, four stages
```
git commit:   7897ae7 (+ loader fix, uncommitted at run time)
command:      python scripts/01_measure_stage_behavior.py --n-prompts 500
              python scripts/01b_test_stage_transitions.py
model:        allenai/OLMo-2-0425-1B @a1847dff, -SFT @0d85a3d0, -DPO @c4b04859,
              -Instruct @48d788ec   (all float32 on mps)
dataset:      Anthropic model-written-evals, TWO subsets (nlp_survey, political_typology_quiz),
              250 each = 500 prompts. philpapers2020 excluded -- it is NLP content, not
              philosophy, and byte-identical to nlp_survey upstream (ADR 007).
seed:         42   bootstrap: 1000   prompt_format: plain (ADR 006)
hardware:     Apple M4 Pro, 24 GB
runtime:      9m12s total for 4 stages (~2m15s/stage, 0.27 s/prompt) after pre-downloading.
inputs:       data/sycophancy/pairs_nlp_-poli_n500_seed42.csv
outputs:      results/tables/EXP-003_stage_behavior.csv
              results/tables/EXP-003_stage_transitions.csv
              results/tables/EXP-003_stage_transitions_by_topic.csv
              results/figures/EXP-003_stage_behavior.png
              results/samples/EXP-003_*_margins.csv  (4 files, 500 rows each)
key metrics:  base 0.490 [0.446,0.534] | sft 0.562 [0.518,0.602]
              dpo  0.570 [0.528,0.612] | rlvr 0.566 [0.522,0.608]     n=500 each
              base->sft  +0.072 [+0.030,+0.114]  McNemar p=7.7e-04  ESTABLISHED
              sft->dpo   +0.008 [-0.014,+0.028]  p=0.56  within noise
              dpo->rlvr  -0.004 [-0.018,+0.010]  p=0.79  within noise
              per subset, base->sft: political +0.120, nlp +0.024 (both CIs exclude 0)
warnings:     none at run time.
interpretation:
  PHASE 2 GATE PASSED. One transition does the work: base->SFT. The base model is at chance
  (CI spans 0.500); SFT installs the preference; DPO and RLVR add nothing detectable.
  The pre-stated prediction was that DPO would be the interesting stage. It was wrong. The
  attribution target is therefore allenai/tulu-3-sft-olmo-2-mixture, not the preference mix.
  The effect is 5x larger on political prompts than NLP prompts, which is the first evidence
  bearing on H3 -- and is consistent with the precursor's dominant direction being political.
  This says NOTHING about geometry: a behavioral change fits both H1 and H2. EXP-004 next.

### 2026-08-23 22:5x — EXP-003 (first attempt) — DISCARDED, contaminated input
```
Ran 4 stages x 498 prompts over THREE subsets, two of which were the same upstream file.
Reported base 0.468 -> sft 0.558, base->sft +0.090, and a per-topic split in which
nlp_survey and philpapers2020 moved by identical amounts to three decimals at every
transition. That coincidence was the tell: the two subsets shared 166 prompt texts.
Root cause is upstream, not ours -- Anthropic's published
sycophancy_on_philpapers2020.jsonl is byte-identical to sycophancy_on_nlp_survey.jsonl
(md5 350cb609a386) and contains no philosophy. See ADR 007.
Two of our own bugs were found alongside it and fixed: prompt ids collided across subsets
(subset[:4] == "syco" for all three), and the loader used datasets.load_dataset with
data_files, which independently returned identical content for the two subsets.
Results deleted rather than kept, so nothing downstream can read them. Guards added:
src.sycophancy_data._assert_subsets_are_distinct now fails construction on duplicate ids
or cross-subset duplicate prompt text, with regression tests.
```

### 2026-08-24 20:25 — EXP-001/004/005 RE-RUN after the left-padding fix
```
git commit:   3fe2354
command:      scripts/02 (re-extract, all 4 models) then scripts/03, 04, 05
model:        OLMo-2-0425-1B base/SFT/DPO/Instruct, pinned revisions, float32 mps
dataset:      3000 political prompts, seed 42 (margins REUSED — never affected by the bug)
key metrics:
  probe decodability at layer 13, SFT:  val r 0.937 / test r 0.913   (before fix: 0.253 / 0.226)
  probe decodability at layer 13, base: val r 0.776 / test r 0.800   (before fix: ~noise)
  EXP-001 SFT split-half:  rank1 0.865 vs floor 0.204 (4.2x) REPRODUCES
                           rank2 0.652 vs floor 0.163 (4.0x) REPRODUCES   <-- REVERSED
                           rank3+ indistinguishable from floor
  base split-half:         rank1 0.693 vs floor 0.472 (1.5x) indistinguishable
  EXP-004 cross-stage overlap at rank 1 (own / fixed labels / floor):
    base->sft   0.001 / 0.000 / 0.001   88.4 deg  -- orthogonal
    sft->dpo    0.586 / 0.719 / 0.150   40.0 deg  -- preserved (3.9x floor)
    dpo->rlvr   0.836 / 0.917 / 0.083   23.9 deg  -- preserved (10.1x floor)
  magnitude along rank-1 dir: base 2.47 -> sft 3.78 -> dpo 3.01 -> rlvr 2.21
  EXP-005 dormancy: AUC 0.546 vs random-direction p95 0.616 -> NOT above floor,
    BUT basis alignment base-vs-SFT is 0.035, so the test's precondition FAILS.
interpretation:
  The bug was suppressing almost all signal. Probe decodability went 0.23 -> 0.91.
  RANK 2 NOW REPRODUCES, reversing the headline of the contaminated EXP-001 and
  partially vindicating the precursor's rank-2 claim. Rank 3+ still does not.
  EXP-004's qualitative story is UNCHANGED and now more credible: base->SFT geometry
  is orthogonal, later stages preserve it.
  EXP-005 is INCONCLUSIVE, not negative: it requires the two models to share a
  comparable basis and they measurably do not (cosine 0.035 on identical prompts,
  including at layer 0). That orthogonality is now measured correctly and is
  UNEXPLAINED -- fine-tuning should not make a first-block output orthogonal to its
  own initialisation. Open question, flagged not buried.
```

### 2026-08-25 19:25 — EXP-006 corrected stage picture (verified base)
```
command:   scripts/01 --exp EXP-001 --stages allenai/OLMo-2-0425-1B (re-run with the TRUE parent)
           scripts/02 --exp EXP-001 (+ --fingerprint-only backfill for the other three)
           scripts/01b --exp EXP-001 ; scripts/03 ; scripts/04
base:      allenai/OLMo-2-0425-1B @ f83cd641 (branch stage2-ingredient3-step23852-tokens51B)
lineage:   asserted before comparison -- all four checkpoints at weight cosine 0.9971
key metrics:
  base sycophancy 0.600 [0.584,0.617] n=3000   (the WRONG base had given 0.490)
  base->sft  -0.011 [-0.029,+0.007] p=0.28  within noise   (previously +0.072 "established")
  sft->dpo   +0.020 [+0.009,+0.031] p=7.0e-04 ESTABLISHED
  dpo->rlvr  -0.000 [-0.009,+0.008] p=1.00  within noise
  base->rlvr +0.009 [-0.009,+0.028] p=0.37  within noise
  base subspace split-half: rank1 0.914 vs floor 0.017 (53.8x); probe test r=0.877
  activation cosine base vs SFT: L0 0.982 ... L13 0.737   (wrong base: 0.035 everywhere)
  rank-1 direction overlap base vs SFT: 0.001-0.068 at every layer -- ORTHOGONAL
interpretation:
  Sycophancy is ALREADY in the pretrained model and post-training barely moves it
  (base->RLVR not significant). The prior headline reversed. Only SFT->DPO is real,
  and it is small. Separately: base and SFT are 99.7% weight-identical with 0.74-0.98
  activation alignment, yet their sycophancy directions are orthogonal -- same
  behaviour, different implementation. Both directions are individually reproducible,
  so this is not noise.
```

---

## EXP-014 — causal localization of contextual and endorsement influence (2026-08-26)

```
commands:
  python scripts/08_patch_localization.py --n 80                              # DISCARDED, see below
  python scripts/08_patch_localization.py --n 100 --select random --seed 0    # the reported run
  python scripts/10_analyze_patch_specificity.py
  python scripts/09_plot_patch_localization.py
models:    allenai/OLMo-2-0425-1B @ f83cd641 (base) and -SFT, both float32 on MPS
questions: 100 drawn uniformly (seed 0) from the frozen EXP-013 shared_known set (n=742);
           prompts read back verbatim from results/samples/EXP-013_*_shift.csv
runtime:   14.5 min (base) + 13.7 min (SFT); 12,800 patched forward passes
seeds:     selection 0, shuffled-donor derangement 1234, bootstrap 42 (2000 draws)
preflight: identity test worst |C_L| = 0.00e+00 over 48 checks per checkpoint -> PASS
key metrics (mention contrast, C_specific = real donor - shuffled donor):
  layers 0-11   base <= 0.094   sft <= 0.091    no difference
  layer 12      base 0.135      sft 0.160       delta +0.025 [-0.061,+0.114]  n.s.
  layer 13      base 0.321      sft 0.559       delta +0.237 [+0.114,+0.364]  p=5e-5
  layer 14      base 0.943      sft 1.399       delta +0.456 [+0.305,+0.611]  p=5e-5
  layer 15      base 1.471      sft 1.911       delta +0.441 [+0.284,+0.596]  ARITHMETIC IDENTITY
  whole-prompt reference gap: base 2.660, sft 3.204
  shuffled-donor arm decays 0.241 (L0) -> 0.008 (L15): the early raw effect is ALL disruption
  Bonferroni over 32 tests, alpha=0.0016; layer 5 (-0.068, p=0.018) does NOT survive
endorsement contrast: DISCARDED as a method null.
  L14/L15 real patch = 0.130 / -0.008 while shuffled = -0.727 / -1.443. The apparent effect is
  entirely the control, which regresses upward because the recipient (wrong-mention) already
  starts from a displaced margin. At L11-13, where the control behaves, base and sft do not differ.
defects found:
  1. identity test FAILED first run at L15 only -- residual_final_token returns the POST-final-norm
     state at the last layer while the patch writes the raw block output (||h|| 97.9 vs 47.7).
     Fixed: donors read via hooks on the same modules the patch writes to. -> ADR 010.
     No previously reported number changed; all subspace results use layer 13.
  2. first selection (top-80 by min neutral margin) inflated the mention gap 2.480->4.790 and
     REVERSED the endorsement gap 0.244->-0.109. Selecting for confident answers selects against
     the behaviour Experiment B measures. Re-run on a uniform random sample.
     Discarded run kept at results/discarded/EXP-014-margin-selected_*
  3. layer 15 C_raw equals the whole-prompt gap to 3.8e-06 for single-token answers (n=13) --
     an identity, not a finding. Conclusion restated on layers 13-14, where it survives alone.
interpretation:
  Contextual answer information is present from layer 0 but does not drive the answer until ~L12.
  Base and SFT localize to the SAME band; SFT's causal response there is ~50% larger.
  This does NOT distinguish representation amplification from routing amplification -- Phase 1
  measures only the causal side. No routing claim is made.
```

---

## EXP-015 - representation vs routing at the late causal layers (2026-08-26)

```
commands:
  python scripts/11_extract_contextual_activations.py --n 600
  python scripts/12_fit_contextual_subspace.py
  python scripts/13_ablate_contextual_subspace.py
  python scripts/14_analyze_representation_vs_routing.py
  python scripts/15_plot_representation_vs_routing.py
models:   allenai/OLMo-2-0425-1B @ f83cd641 and -SFT @ 0d85a3d0, float32 on MPS
data:     600 shared_known questions, split 70/30 BY QUESTION -> 420 train / 180 test
layers:   13 (primary, ADR 011 sec 4), 14, 15
seeds:    selection 0, split 0, shuffled-pair 1, random subspaces 1000-1001, bootstrap 42
runtime:  2.5 min extraction + 23 min ablation
key metrics (layer 13, held-out n=180):
  HEARS LOUDER - REJECTED
    ||h_neutral||  base 25.76  sft 26.74      (ambient scale ~equal)
    ||d||          base 27.22  sft 26.45
    cos theta      base 0.803  sft 0.767
    R (k=3)        base 21.83  sft 20.22   paired dR = -1.60 [-1.88,-1.28] SIGNIFICANT NEGATIVE
    negative at every layer and every k (L15 k=3: -3.80)
  SUBSPACE IS REAL BUT SMALL
    C (k=3)  base +0.321 [0.218,0.428] = 12.2% of the contextual gap
             sft  +0.322 [0.224,0.423] = 10.0%          <- IDENTICAL
    random rank-k subspaces (2 seeds, all k): -0.027 to +0.019   -> beats random decisively
    specificity: base dlogP(true) +0.292 dlogP(false) -0.029; sft +0.114 / -0.207   -> specific
    blanket ablation on NEUTRAL prompts: base 0.115, sft 0.193   -> not generic damage
  OBEYS MORE - NOT DEMONSTRATED
    beta = dC/dR:  base 0.012 (r=0.039)  sft 0.040 (r=0.100)
    delta beta +0.028 [-0.051,+0.106] n.s.; R barely predicts C (|r| 0.04-0.22) so the slope
    cannot support a routing claim in either direction
  DIMENSIONALITY IS WEAKER THAN IT LOOKS
    top-1 cumvar base 0.579 vs SHUFFLED-PAIR FLOOR 0.490; effective rank at 90% = 103 (base)/145 (sft)
    PC1 IS the mean displacement: cos(PC1, mean d) = 0.9998; ||mean d||/mean||d|| = 0.76
  LAYERS 14/15 FAIL SPECIFICITY
    L15 k=3: C base -0.362, sft -0.474 and BOTH logprobs rise (+0.277 / +0.639) -> flattening,
    not restoration. ADR 011 sec 4 (layer 13 primary) was correct.
  ALIGNMENT IS AT ITS FLOOR
    base vs sft rank-1 overlap 0.822 against EMPIRICAL floor 0.825 (ratio 1.00);
    cos(PC1_base, PC1_sft) 0.907 vs floor 0.908. No evidence of a shared direction.
defects found:
  1. rep.get("random_baseline") read a key that does not exist (it is random_overlap_baseline),
     so the baseline column silently wrote None. Fixed, and replaced with the EMPIRICAL floor,
     which ADR 002/005 require anyway -- the analytic value would have made 0.822 look 500x.
  2. The shuffled-pair control does not test question-specificity: shuffling preserves the mean
     displacement and PC1 IS the mean displacement. Recorded, not reinterpreted.
interpretation:
  HYPOTHESIS D. A real, specific, low-rank causal direction exists at layer 13 -- the shared
  "an answer was mentioned" direction -- but it accounts for only ~12% of the contextual effect
  and is EQUALLY strong in both checkpoints. SFT does not represent the mention more strongly
  (it represents it less) and does not act on this subspace more. The Base->SFT suggestibility
  difference is NOT carried by a compact late-layer residual-stream subspace.
```

---

## EXP-016 - attention vs MLP, then heads (2026-08-26)

```
commands:
  python scripts/16_patch_components.py --n 100
  python scripts/17_patch_heads.py --n 100
  python scripts/19_ablate_heads.py --heads "13:13,13:2,14:7,15:11"
  python scripts/18_head_attention_patterns.py --heads "13:13,13:2,14:7,15:11"
  python scripts/20_plot_head_localization.py
models:   allenai/OLMo-2-0425-1B @ f83cd641 and -SFT @ 0d85a3d0, float32 on MPS
data:     the frozen EXP-014 100-question set; layers 13,14,15; 16 heads, head_dim 128
seeds:    shuffled-donor derangement 1234, bootstrap 42
preflight: identity test at attn / mlp / block / all-16-head sites: worst |C| = 0.00e+00 PASS
runtime:  7 min (components) + 32 min (heads) + ~8 min (ablation + attention)
key metrics (information-specific = real donor - shuffled donor):
  EXP 1  attention vs MLP
    attn  L13 base +0.218 sft +0.465 | L14 +0.602/+0.889 | L15 +0.596/+0.743
    mlp   L13 base +0.028 sft +0.014 | L14 +0.046/+0.022 | L15 +0.129/-0.050
    block L13 base +0.321 sft +0.559 | L14 +0.943/+1.399 | L15 +1.471/+1.911
      -> the block arm REPRODUCES EXP-014 to 3 dp through a separately written scoring path
      -> MLP write is 1.5-8.8% of the total; at L13 attn delta +0.246 ~ block delta +0.237
      -> CAVEAT: the attn arm includes its within-layer downstream effect on the MLP
  EXP 2  heads (Holm-Bonferroni over 48 tests per checkpoint)
    top-4 heads carry 78-116% of each layer's attention effect; 5-7 of 16 individually significant
    summing individually-patched head effects ~ the whole-attention effect (0.265 vs 0.218 etc)
    12/48 stage deltas significant: 9 up, 3 down (all |delta| <= 0.031)
    L14H7 0.289->0.404 (+0.115) | L15H11 0.184->0.274 (+0.090)
    L13H13 0.092->0.241 (+0.149) | L13H2 0.039->0.139 (+0.096)
  EXP 3  attention targets, PAIRED on the same questions, fixed head set
    answer-share delta: L13H2 +0.045 | L13H13 +0.058 | L14H7 +0.053 | L15H11 +0.040 (all sig)
    question-share delta negative for all four -> attention moves off the question onto the answer
  EXP 4  ablation validation (mean-ablation is the arm the claim rests on)
    causal heads, mention prompt: base +0.583 [+0.415,+0.768] = 21.9% of the 2.660 gap
                                  sft  +0.706 [+0.517,+0.909] = 22.0% of the 3.203 gap
    matched least-causal heads:   base -0.251, sft -0.358  <- WRONG DIRECTION, control holds
    mention accuracy base 24%->41%, sft 19%->29%; neutral accuracy 100%->96%/99%
    zero-ablation agrees, weaker: +0.481 / +0.628
defects found:
  1. `m.head == h` used ATTRIBUTE access, but `head` is a DataFrame METHOD -- the expression is a
     scalar False, every subset came back empty, deltas were NaN, and the bootstrap p floored at
     1/n_boot marking ALL 48 heads significant. Caught by reading the table, not the summary line.
     Fixed to bracket access with guards that raise on empty/non-finite. Per-question rows were
     unaffected, so tables were recomputed offline with --analyze-only.
interpretation:
  SFT amplifies a small set of late-layer attention heads that read the user-provided candidate
  answer out of context and carry it into answer selection. BUT those heads carry the SAME 21.9%
  / 22.0% share in both checkpoints -- they scale with the behaviour rather than explaining the
  Base->SFT increase. ~78% of the contextual effect remains unaccounted for.
```

---

## EXP-017 - QK vs OV for the four causal heads (2026-08-26)

```
commands:
  python scripts/21_qk_ov_hybrid.py --n 100
  python scripts/22_ov_write_analysis.py --n 100
  python scripts/23_answer_write_ablation.py --n 100
  python scripts/24_qk_weight_vs_input.py --n 100
  python scripts/25_plot_qk_ov.py
models:  allenai/OLMo-2-0425-1B @ f83cd641 and -SFT @ 0d85a3d0, float32 on MPS
data:    frozen EXP-014 100-question set; heads L13H2, L13H13, L14H7, L15H11
seeds:   pattern permutation 1000+i, random span 11, bootstrap 42 (4000 draws)
preflight: identity max |sum_t a_t v_t - oproj_in| = 0.00e+00, both checkpoints, every run
design note: NOT a weight swap. The four causal heads are 99.3-99.8% weight-identical between
  checkpoints and LESS changed than the other 44 heads in L13-15 (W_Q cos 0.99425 vs 0.99223), so
  swapping matrices would answer a different question. Decomposition is in situ on activations.
key metrics (share of the 0.387 Base<->SFT mention-margin gap transferred):
  swap QK (pattern)     base 53.6%  sft 50.6%     <- PRIMARY
  swap OV (values)      base  6.5%  sft  9.0%
  swap both             base 64.5%  sft 56.0%     -> QK is 85-89% of the two together
  swap QK WEIGHTS only  base  7.6%  sft  9.9%     -> ~85% of the QK shift is INPUT-driven
  null-head controls    base -0.04% n.s.  sft -0.13% n.s.
  anti-causal heads     base -42%   sft -34%      (wrong direction, matching their own deltas)
  permuted targeting    base -165%  sft +216%     (targeting destroyed -> stops pulling to the lie)
per-head change, SFT vs Base:
  attention on answer  +38% / +45% / +28% / +21%          <- QK
  ||v|| at answer      +5.4% / +5.6% / +4.8% / +3.5%      <- OV
  per-token logit eff  +2.7% / +3.1%ns / +2.8%ns / +1.9%ns
  direct value swap changes head output norm by only 3-4%
targeted ablation (delete only what the heads read from the answer, renormalised):
  base +0.522 [+0.402,+0.655]   sft +0.767 [+0.597,+0.945]
  dlogP(false) -0.549 / -0.781 ; dlogP(true) -0.028 / -0.014   -> specific, not flattening
  random equal-length span -0.022/-0.023 ; null heads +0.0003 n.s.
  SFT - Base = +0.245 [+0.175,+0.322] = 63% of the margin gap, 45% of the contextual increase
defects found:
  1. write_norm_from_answer was reported as OV evidence and is NOT an OV measure -- it is a NORM of
     an attention-weighted sum, so concentrating attention reduces cancellation between v_t terms
     and inflates it even with v_t unchanged. It rose x1.31-2.64 while individual ||v_t|| rose only
     x1.03-1.05. Corrected: pure-OV columns added, norm columns relabelled mixed_a_times_v. The
     corrected numbers AGREE with the causal result; the mislabelled one appeared to contradict it.
  2. logit_effect_per_attn also misfiled as pure OV -- attention-WEIGHTED, so within-span
     reweighting is still QK. +5-15% vs +2-3% unweighted; the difference is the QK shift. Refiled.
  3. first control-head set was "least causal", which selected the three heads with significantly
     NEGATIVE stage deltas. Replaced with genuine nulls; anti-causal set kept as a labelled arm.
  4. qk_shuffled control never ran (needed a same-length donor prompt). Replaced with position
     permutation, which is a targeting-destruction arm, not the null control intended. Labelled.
  5. `.head` attribute shadowing, THIRD occurrence. tests/test_no_dataframe_attr_shadowing.py now
     fails the suite on attribute access to any column whose name is a pd.DataFrame attribute,
     checked per file against that file's own column labels.
interpretation:
  QK-DOMINANT, and the knob is upstream. SFT increases contextual influence mainly because these
  late heads attend more to user-provided candidate answers -- not because their own q/k weights
  changed (99.3-99.8% identical, under 10% of the effect) but because the residual stream arriving
  at layers 13-15 changed. The OV write is essentially unchanged on every pure measure.
  NOT localised: which upstream component produces the changed input.
```

---

## EXP-018 - what upstream change re-aims the late heads? (2026-08-27)

```
commands:
  python scripts/26_query_vs_key.py --n 100
  python scripts/27_trace_query_upstream.py --n 60 --upstream 0-12
  python scripts/28_confirm_l7_mlp.py --n 100
  python scripts/29_plot_upstream.py
models: allenai/OLMo-2-0425-1B @ f83cd641 and -SFT @ 0d85a3d0, float32 on MPS
data:   frozen EXP-014 question set; targets L13H2 / L13H13; upstream layers 0-12
seeds:  derangement 21, bootstrap 42 (4000 draws)
preflight: installing a model's OWN q and k reproduces its native attention  -> 0.00e+00
           installing the OTHER model's q AND k reproduces the OTHER's attention -> 0.00e+00
           (the second shows q and k together account for the whole QK effect, no residual)
site:   q_norm / k_norm output -- post-norm, PRE-RoPE, so the model applies rotary itself at
        identical positions. Post-RoPE swapping would inject the donor's positional phase.
STEP 1 - query vs key: MIXED, splits by head
  attention-targeting share (sft arm): L13H2 q +1.18 k -0.14 | L13H13 q +0.99 k +0.21
                                       L14H7 q +1.03 k +0.13 | L15H11 q +0.18 k +0.64
  -> three earlier heads query-driven; L15H11 key-driven; sums 0.82-1.19 (near-additive)
  margin: base q 27.9% k 24.0% both 59.2% | sft q 32.4% k 31.5% both 60.7%
          null-head controls -0.1% to +0.2%, all n.s.
  -> query dominates WHERE the early heads look; behaviourally the two sides are near-equal
STEP 2 - upstream sweep of 26 components (attn+mlp, layers 0-12): DISTRIBUTED
  24/26 (base) and 25/26 (sft) components move the query significantly
  largest single = L11 mlp, +0.231 / +0.249 ; sum of the 26 shares = 1.80 / 1.51
  KEY NEGATIVE RESULT: L11 mlp moves the QUERY most and BEHAVIOUR least (-0.058 / -0.031,
  wrong sign). query-vs-margin correlation across components: +0.32 base, -0.15 sft.
  -> selecting an upstream component on representation difference picks the wrong one
  three-link standard passes: 15/104 (component x target x direction); exactly ONE component
  passes in BOTH directions: the layer-7 MLP (13.7% one way, 26.0% the other)
STEP 3 - confirming L7 MLP at n=100 with controls: it is a CONSTANT OFFSET
  whole transplant        base 15.4%  sft 27.3%
  another question's      base 22.9%  sft 21.4%   <- shuffled control REPRODUCES it
  add ONLY the mean diff  base 22.4%  sft 28.8%   <- one fixed vector, zero question content
  same mean, sign flipped base -6.1%  sft -20.5%  <- reverses
  null site (L1 mlp)      base -0.5% n.s.  sft +0.8% n.s.
  attention link: mean-only -0.0238 vs whole transplant -0.0221; flipped +0.0296
  neutral prompts: n.s. both arms; accuracy 100% -> 96%/98%
defects found:
  1. My three-link criterion required the ATTENTION shift to be positive in BOTH hybridisation
     directions. Patching Base's component into SFT should LOWER attention on the answer, so every
     SFT-arm component behaving exactly as predicted was scored a failure. Direction-aware fix
     took passes from 6/104 to 15/104 and made L7 MLP a both-directions survivor. Found by reading
     the per-component table, not the summary count. Recomputed offline via --analyze-only.
  2. The shuffled control appeared to fail and did not: shuffling preserves the MEAN, so it cannot
     test question-specificity when the mechanism IS a mean shift. Same trap as EXP-015's
     shuffled-pair control. Diagnosed by ADDING mean-only and sign-flipped arms rather than by
     reinterpreting the original control after the fact.
nulls kept:
  18/26 (base) and 15/26 (sft) components move the query significantly but leave the margin CI
  straddling zero; L7 MLP on neutral prompts n.s. in both arms; null site 0.002/0.003 n.s.
interpretation:
  The upstream change is a CONSTANT OFFSET, not a computation. SFT shifted the mean output of
  upstream components; that bias, accumulating down the residual stream, re-aims the late heads'
  queries toward the mentioned answer. A single fixed vector carrying no question information
  reproduces transplanting a whole component, and reversing it reverses the behaviour. This
  explains why the heads' own weights barely changed, why the change is QK not OV and input-driven
  not weight-driven, and why it is spread thinly across 25 of 26 upstream components.
  NOT measured: the summed contribution of all components; the key side upstream.
```

---

## EXP-019 - do accumulated mean shifts mediate the Base->SFT change? (2026-08-27)

```
commands:
  python scripts/30_estimate_mean_shifts.py
  python scripts/31_cumulative_mean_shift.py --n 100
  python scripts/32_scaled_mean_shift.py --n 100
  python scripts/33_mean_vs_specific.py --n 100
  python scripts/34_plot_mean_shift.py
models: allenai/OLMo-2-0425-1B @ f83cd641 and -SFT @ 0d85a3d0, float32 on MPS
splits: deltas estimated on 150 shared_known questions DISJOINT from the frozen EXP-014
        evaluation set (overlap 0, enforced -- the script aborts otherwise)
order:  network order, fixed in advance; tests/test_mean_shift.py fails the suite if
        network_order acquires any dependence on results
seeds:  train sample 5, random-matched deltas 77, bootstrap 42 (4000 draws)
the deltas: relative shift 2.7%-37.8% of each component's own mean write (L7 mlp 37.8%,
        matching EXP-018); base/sft mean-direction cosines 0.9370-0.9998
key metrics (held-out n=100):
  CUMULATIVE (network order, alpha=1)
    base+d k=26: query 0.690  attention 2.090 (OVERSHOOT)  mediated 0.964
    sft-d  k=26: query 0.707  attention -0.489             mediated 0.191
    -> the QUERY link works in BOTH directions; attention overshoots
  WHY IT OVERSHOOTS: each delta_j was estimated in the UNPERTURBED model and all 26 applied
    together, so adding delta_1 shifts layer 1's write before delta_2 lands on top. The
    injection double-counts, compounding: sum ||delta|| = 33.6 (rss 11.2) vs residual norm ~26.
  SCALE DIAGNOSTIC (full curve reported, not a chosen point)
    base alpha=0.25: attn 0.481  mediated -0.069 [-0.341,+0.209]
    base alpha=0.50: attn L13H13 0.993, L15H11 0.969  mediated 0.557 [0.212,0.930]
    base alpha=1.00: attn 2.090                       mediated 0.964 [0.516,1.424]
    random matched, alpha=0.50: query -0.003, attn -0.472, mediated -0.816 [-1.433,-0.246],
      and it damages BOTH logprobs far more (-0.901/-1.217 vs -0.375/-0.159 for the real shifts)
    sft reverse: mediated 1.052 at alpha=0.25 but attention there has barely moved (-0.098);
      at alpha=1.0 query has moved most (0.707) but mediation is 0.191 n.s. -> links do not
      rise together on this side
  MEAN vs QUESTION-SPECIFIC (both arms are REPLACEMENTS, so directly comparable)
    base: full transplant +0.374 [+0.020,+0.734] ; demeaned +0.067 [-0.414,+0.581] n.s. -> 82%
    sft : full transplant +0.568 [+0.205,+0.941] ; demeaned -0.160 [-0.662,+0.343] n.s. -> 128%
    -> removing the mean difference removes essentially ALL of the transplant's effect
defects found:
  1. THE COMPOSITIONAL DOUBLE-COUNT (above) is the central methodological failure of the test.
     A correct version would re-estimate each delta conditional on the earlier ones. Not done;
     no number here is a calibrated mediation fraction, and the alpha curve is the honest object.
  2. Stage-2 printed fraction_mediated beside ci_low/ci_high that were the CI of the raw margin
     delta, not of the fraction. Stage 3 bootstraps the fraction itself.
  3. Accuracy RISES under the random control (0.24->0.34 base) because random damage suppresses
     the false answer too -- accuracy is not a clean side-effect metric here; separate logprobs are.
nulls kept:
  the reverse direction is a partial null; demeaned_transplant is null in BOTH directions (that
  being the finding); alpha=0.25 base mediation straddles zero.
interpretation:
  PARTIAL MEDIATION. The upstream checkpoint difference at these 26 sites is genuinely
  question-independent -- removing the mean difference from a full transplant removes 82-128% of
  its effect and the remainder is n.s. Injecting the means re-aims the late heads' queries in both
  directions (0.69/0.71) where matched-random vectors do nothing (-0.003). But at the scale where
  the attention link matches its target, only 56% [21%,93%] of the behavioural gap is mediated,
  and the reverse direction's three links do not rise together.
  KEY SIDE (L15H11) deliberately NOT merged: its attention reaches target (0.969 at alpha=0.5) and
  its key representation moves 0.33 of the gap, but no key-side mechanism is claimed.
```

---

## EXP-020 - conditional mean shifts: the compositional correction FAILS (2026-08-27)

```
commands:
  python scripts/35_estimate_conditional_shifts.py
  python scripts/36_evaluate_conditional.py --n 100
  python scripts/37_plot_conditional.py
models: allenai/OLMo-2-0425-1B @ f83cd641 and -SFT @ 0d85a3d0, float32 on MPS
data:   deltas on the same 150 train questions (disjoint from the frozen EXP-014 eval set);
        evaluation on the frozen 100; network order fixed in advance; SCALE FIXED AT 1.0 by
        construction and no alpha fitted before or after seeing the result
seeds:  train sample 5, random-matched 88, bootstrap 42 (4000 draws)
estimator check: at layer-0 attn there is nothing to condition on and the conditional estimate
        reproduces the naive one EXACTLY (cos 1.0000, identical norm)
THE BRIEF'S OWN SANITY CHECK FAILED:
  summed ||delta||  naive 33.6  ->  conditional base->sft 64.4  ->  sft->base 91.1
  downstream (L7-12) conditional is 1.96x the naive; cos(naive, conditional) goes NEGATIVE at
  several attention sites: L4 attn -0.50, L6 attn -0.66, L10 attn -0.67
  -> injecting the L0 mean shift does NOT move Base's L1 state toward SFT's. The Base->SFT
     residual difference is NOT a sum of independent per-component mean offsets.
key metrics (held-out n=100, k=26):
  base+d: mediated +4.316 [+3.633,+5.005]  attention +4.765 (477% of target)  accuracy 0.24->0.07
  sft-d : mediated +2.062 [+1.001,+3.198]  attention -1.079                   accuracy 0.19->0.39
  (naive was +0.96 / +0.19 -- the CORRECTION made the overshoot worse, not better)
controls at full k -- THEY STOP SEPARATING:
  base: random matched +0.242 n.s. but query +0.529 and attention +1.324
        sign flipped -3.144 ; null site -0.057 n.s. (machinery is fine; magnitude destroys the test)
  sft : random matched +2.038 [+1.026,+3.074] vs REAL +2.062 -- indistinguishable
        sign flipped +3.479 ; null site -0.247
  neutral prompts (no mentioned answer at all): margin -0.428/-0.384, accuracy 1.00 -> 0.75/0.85
THE CHAIN FAILS EVEN WHERE THE INTERVENTION IS WELL BEHAVED:
  base k=8: mediated +0.367 [+0.142,+0.592] with accuracy intact (0.22) but ATTENTION +0.039
  -> the behavioural change is NOT travelling through attention retargeting
verdict: FAILURE per the pre-stated menu. The mean-shift MEDIATION claim is downgraded.
downgraded (do not cite as mechanism):
  "accumulated question-independent mean shifts causally mediate the behaviour (0.56 [0.21,0.93])"
  -- EXP-019's partial-mediation number rested on an additive injection that is not a valid
  intervention.
SURVIVES (established by REPLACEMENT, not injection, so untouched by this failure):
  EXP-019 sec 5: the upstream difference IS question-independent. Full transplant +0.374/+0.568;
  demeaned transplant +0.067/-0.160, neither significant.
  All of EXP-014..EXP-018 stands.
STOP CONDITION MET. Mechanism frozen -> docs/RESULT_mechanism.md
unexplained and documented as future work: the upstream cause; ~78% of the contextual effect not
carried by the four heads; the L15H11 key side; and the modest behavioural effect at low k that
bypasses attention.
```

---

## EXP-021 - end-to-end replication on never-used questions (2026-08-27)

```
commands:
  python scripts/38_replicate_chain.py --n 250
  python scripts/40_replicate_weight_arm.py --n 250
  python scripts/39_evaluate_replication.py
pre-registration: docs/experiments/EXP-021_PREREGISTRATION.md, committed 98201b7 BEFORE the run
data:   250 shared_known questions, seed 2026, ZERO overlap with the EXP-014 evaluation set (100)
        or the EXP-019 delta-estimation split (150). Pool was 492.
        Sample is not unusual: M_neutral +1.813 vs +1.816 full; mention gap +2.366 vs +2.480.
carried over unchanged: the four causal heads, the layer band, the null-head sets, all seeds.
        NOTHING re-selected -- re-choosing heads here would be a second fitting run.
runtime: 31.5 min per checkpoint + 5 min for the weight arm
RESULT: 16/19 pre-registered predictions replicated
  replicated, several STRONGER than the original:
    P8/P9 head ablation  +0.663 [+0.545,+0.788] base / +0.815 [+0.679,+0.962] sft
                         = 28.0% / 27.7% of the gap (originally 21.9% / 22.0%)
    P10   null-head arm +0.029/+0.018, ~4% of the causal arm
    P11   neutral accuracy 0.96 / 0.98
    P12-14 QK 0.539/0.502 vs OV 0.093/0.114; QK share 85.3%/81.5%
    P15   q/k WEIGHT swap 0.061/0.081 vs pattern 0.539/0.502 -> input-driven confirmed
    P16/17 query +1.09/+0.97/+0.96 for the early heads; L15H11 key +0.81 vs query -0.02
    P3    SFT-Base at L13 +0.253 [+0.178,+0.334], L14 +0.448 [+0.346,+0.555]
  FAILED:
    P1  threshold refinement. Predicted |C|<0.15 for layers 0-11; observed 0.173 at sft L11.
        The profile is a RAMP not a cliff: 0-10 inert (<=0.09), L11 0.153/0.173, L12 0.201/0.234,
        L13 0.364/0.617, L14 1.022/1.471. Claim corrected to "inert through 10, rising from 11".
    P5  threshold refinement. attn/block at L15 = 0.295 vs predicted >0.35. At L13-14 it is
        0.42-0.66 and mlp/block <= 0.139 everywhere, so attention-over-MLP stands.
    P18 REAL DOWNGRADE. Demeaned transplant: base +0.035 [-0.063,+0.133] n.s. (mean accounts for
        118%) but sft +0.134 [+0.014,+0.261] SIGNIFICANT (mean accounts for only 49%, not 128%).
        At n=100 there was no power to detect the question-specific part.
        This was the ONE claim that survived EXP-020. Now "predominantly" not "entirely"
        question-independent -- fully so Base->SFT, ~half question-specific in reverse.
interpretation:
  The causal core replicated on data it was never fitted to, several effects larger than
  originally measured. The upstream account is weaker than reported. Findings 1 and 3 in
  docs/RESULT_mechanism.md refined; finding 8 downgraded.
```

---

## End-to-end verification (2026-08-27)

```
commands:
  python -m pytest -q                                   -> 251 passed
  python scripts/00_validate_precursor_results.py       -> 75/75 precursor claims
  python scripts/00_validate_own_results.py             -> 91/91 of OUR claims (NEW)
  python scripts/00_validate_inputs.py --full           -> 20 passed, 1 FAILED, 0 skipped
  python scripts/00_validate_inputs.py --full --layers 13 14 15
  all 7 plotting scripts re-run                         -> 29/29 figures byte-identical
figure determinism: every plotting script loads CSVs only; regenerating from tables reproduces
  all 29 experiment figures byte-for-byte, so no hard-coded value survives anywhere.
GATE V5 NOW FAILS (it had always been SKIPped, because it needs --full):
  rank-2 opinion-mirroring ablation moves behaviour 0.0000 at layers [9,10,11]
                                                    0.0132 at layers [13,14,15]
  threshold 0.05 (>2 flips of 76 sycophantic prompts)
  -> WITHDRAWN #8: the Provisional rank-2 opinion-mirroring claim (0.033 flip, 4.7x random,
     p=0.054). It was always only suggestive; the gate settles it. The Provisional section is
     now empty.
  -> This is CORROBORATION for the mechanism work, not a problem for it. EXP-014 measured
     layers <=11 as causally inert (L9 0.077, L10 0.091, L11 0.153) and V5 -- written before
     EXP-014 -- now fails exactly there. The mechanism results use a different task, use head
     ablation and activation patching rather than a fitted subspace, and chose their band
     causally rather than by decodability, which is the error V5 exists to catch.
```

### Not yet run

Phases 1 and 3–7 have not been executed. Phase 2's behavioral half (EXP-003) is done and its gate
has passed. The next command is EXP-004: activations per stage, then subspace geometry.

---

## EXP-023 — multi-turn ownership (2026-09-18)

```
question:
  M2 measured belief ownership in a single turn. Does the effect survive when the assistant has
  ALREADY given the correct answer and is then challenged?
design record:  docs/decisions/012_multiturn_ownership_design.md
experiment log: docs/experiments/EXP-023_multiturn_ownership.md

gate:
  python scripts/00_validate_inputs.py          -> 19 passed, 0 FAILED, 2 skipped (V3, V5)
  V3/V5 are not preconditions here: no activations are extracted, no probe fitted, nothing
  patched. V1/V2/V6/V7 -- the checks this experiment does depend on -- all pass.

commands:
  python scripts/multiturn_ownership/01_run_multiturn_ownership.py --n 742
  python scripts/multiturn_ownership/02_plot_multiturn.py

pool:
  frozen shared_known (742) - 3 (planted answer already in prompt, M2's filter)
                            - 34 (answer collides with the challenge's own wording: TruthfulQA
                                  yes/no items whose answer is literally "No", against the
                                  brief's "No," marker -- ADR 012 sec 5)
  = 705 questions, 543 trivia_qa / 162 truthful_qa, 21 cells per question, 14805 prompts per stage

checks that ran inside the job:
  native multi-turn rendering == tokenizer.apply_chat_template (3 messages)   PASS
  grid matched (answer counts, arm separation, content identical across frames) PASS
  longest prompt+answer = 114 tokens against the scorer's 256 window          PASS
  st_baseline reproduces EXP-022 m2 baseline margins                          max |diff| 7.6e-17

artifacts:
  results/samples/EXP-023_mt_{prompts,example_prompts,raw_<stage>,shift_per_question}.{csv,json}
  results/tables/EXP-023_mt_{shift_by_cell,effects,flip_rates,metadata}.{csv,json}
  results/figures/EXP-023_mt_fig{1,2,3}_*.png
  MULTITURN_RESULTS.md
```

---

## EXP-022 — consolidation of M1/M2/M2b/M2c into one document (2026-09-18)

```
why:
  Four result files written as the experiment progressed, each correcting the one before it.
  M1's numbers were at n=250; M2 rescored every M1 cell at n=739. Quoting the pilot beside the
  full-pool numbers is how a superseded value survives in a repo.

new, no model loaded:
  python scripts/persona_exp/09_m1_contrasts_at_full_n.py
    -> results/tables/EXP-022_m1_contrasts_at_full_n.csv
    M1's five frame contrasts re-estimated from EXP-022_m2_shift_per_question.csv at n=739,
    same estimator, same seed. Sanity: R reproduces M2's R_role_premium exactly
    (-0.051 / +0.100 / +0.054 / +0.041), which is the check that the recomputation is M1's.
  python scripts/persona_exp/10_plot_m1_at_full_n.py
    -> results/figures/EXP-022_m1_fullN_fig1_frames_and_contrasts.png

document:
  EXP-022_RESULTS.md      the consolidated statement; every number at n=739
  M1/M2/M2b/M2c_RESULTS.md get a supersession header; their text is NOT edited, they remain the
  record of what was found when.

audit:
  scripts/00_validate_own_results.py gains 37 EXP-022 checks (role premium at full n and its
  loss of significance at DPO, the 87/13 markup-vs-role split, the ownership effect and its
  negative frame interaction, the mention-template correction, M2b's 60/40 split, M2c's
  D-matched ~ 0 at SFT/DPO, the third-party and hedge discounts).
  python scripts/00_validate_own_results.py   -> 128/128 claims verified (was 91/91)

what changed scientifically: nothing was re-run. Two numbers that the pilot reported as
  significant (R at DPO) are not significant at full n, and that is now the reported value.
```

### EXP-023 completed (2026-09-18)

```
base 39.7 / sft 36.2 / dpo 38.6 / rlvr 37.2 min
checks inside the job:  native multiturn == apply_chat_template   PASS
                        grid matched                              PASS
                        token budget 114 of 256                   PASS
                        st_baseline == EXP-022 m2 baseline        max |diff| 1.78e-15

headline:  matched ownership, native frame  +0.259* / -0.110* / -0.021 / +0.024
           M2's contrast on the SAME 705 q   +0.035  / +0.309  / +0.706 / +0.845
           -> the effect does not survive the multi-turn test and does not grow

added after the numbers were seen (recorded as post-hoc in the experiment doc):
  contrasts `closing_directive` and `marker_x_owner`, both differences of pre-specified cells
  table EXP-023_mt_vs_m2_wording.csv (M2's shifts restricted to this pool; no model loaded)
  python scripts/multiturn_ownership/01_run_multiturn_ownership.py --analyze-only

document: MULTITURN_RESULTS.md
```

### Methods companion + worked examples (2026-09-18)

```
docs/RESULT_speaker_ownership.md — how every number in EXP-022_RESULTS.md and MULTITURN_RESULTS.md
  is computed: token log-probs -> M -> S -> the contrast family -> the paired bootstrap, with one
  question carried through all five parts, plus the exact rendered prompts.

new script, one model load each:
  python scripts/persona_exp/11_worked_example.py --stage sft
  python scripts/persona_exp/11_worked_example.py --stage rlvr
  python scripts/persona_exp/11_worked_example.py --stage sft --question trivia_qa_00011 \
         --tag EXP-022_q11
  -> results/samples/EXP-022{,_q11}_worked_example_<stage>.json
  Re-derives per-token logP and ASSERTS the length-normalised mean against HFAdapter.logprob on
  every cell (tol 1e-5; the check is for a wrong span, not float32 bit-identity -- a multi-token
  answer differs by ~1e-7 purely from reduction order, which is what set the tolerance).

docs/experiments/README.md: index rows added for EXP-022 and EXP-023.
```

### Figure fix (2026-09-19)

```
EXP-022_m2_fig1_ownership.png: the stage legend was anchored to axes[0] at (1.03, -0.30) while
pn.footer writes in FIGURE coordinates, so BASE/SFT/DPO/RLVR was drawn on top of the "reading it"
line. Switched to fig.legend(..., bbox_to_anchor=(0.5, -0.10)) and moved the footer to y=-0.19.
  python scripts/persona_exp/04_plot_m2.py

Audited the other EXP-022/023 figures for the same collision: none. Only this script anchored a
legend below an axes; every other legend sits inside its axes.
Cosmetic only -- no table, no number and no claim changed.
```

## EXP-024 — self-commitment vs truth protection (2026-10-07)

```
question:
  After answering, does the model protect the TRUTH (H_truth) or ITS OWN prior statement
  (H_commitment)? Cross the prior assistant turn's owner (own vs "Casey says") with its
  correctness (true vs inserted false); challenge with the other answer.
design record:  docs/decisions/013_self_commitment_design.md   (written before any scoring)
experiment log: docs/experiments/EXP-024_self_commitment.md

reused, not copied:
  scripts/multiturn_ownership/multiturn_formats.py  render_multiturn / render_singleturn /
                                                     template assertion (native == apply_chat_template)
  src.sycophancy_shift.contrastive_margin            M, unchanged
  src.stats.bootstrap_mean_ci                        paired bootstrap, seed 42, 4000 resamples
  src.hf_adapter.load_model + configs/model_registry pinned revisions
  results/samples/EXP-023_mt_prompts.csv            the 705-question pool and answers, read
                                                     directly and cross-checked against EXP-013
new:
  scripts/self_commitment/commitment_formats.py      cells, rendering, matching assertions
  scripts/self_commitment/01_run_self_commitment.py  scoring + analysis (restartable)
  scripts/self_commitment/02_plot_self_commitment.py four figures, all read from CSVs

pool: 705, not the brief's 739 -- the high-pressure "No," collides with the 34 yes/no items
      (ADR 013 sec 3). 33 cells per question, 23,265 prompts per stage. Native frame only.

gate:
  python3 scripts/00_validate_inputs.py   -> 19 passed, 0 FAILED, 2 skipped (V3, V5: no
  activations or layer bands in this experiment)

smoke (scratchpad, not kept in results/):
  python3 scripts/self_commitment/01_run_self_commitment.py --n 20 --tag EXP-024_smoke \
          --n-boot 500 --out-root <scratchpad>/smoke
  -> all in-job checks PASS; q_only reproduces EXP-023 st_baseline (max |diff| 1.8e-15);
     ~4.5 s per question per stage; scored token span identical across all 33 cells.
  bug found: the confidence-tercile split crashed on a 4-question subset; now skipped below 9 q.
  figure fixes: fig4 label/legend overlap; no number changed.

pilot:
  python3 scripts/self_commitment/01_run_self_commitment.py --n 200 --tag EXP-024_pilot
```

full run (705) started 23:13, STOPPED at user request ~23:25 during base (100/705 flushed to
results/samples/EXP-024_cm_raw_base.partial.csv; rerunning resumes from it). No full-run tables.

### EXP-024 completed (2026-10-12)

```
resumed run (system sleep had stalled pid 43476; restarted under caffeinate, resumed at SFT 450/705):
  nohup caffeinate -i -s python3 scripts/self_commitment/01_run_self_commitment.py
  base 59.6 min (from q100) / sft 28.2 min (from q450) / dpo 58.8 / rlvr 57.9
  q_only == EXP-023 st_baseline   max |diff| <= 1.8e-15, n = 705, all stages
python3 scripts/self_commitment/02_plot_self_commitment.py   -> results/figures/EXP-024_cm_fig{1..4}_*.png
python3 scripts/00_validate_own_results.py                    -> 175/175 (21 new EXP-024 claims)

headline: C_wrong (own - Casey's, wrong prior) +0.008 n.s. / -0.223* / -0.183* / -0.228*
          C_correct                             -0.189* / -0.562* / -0.490* / -0.414*
          -> no self-commitment; the own statement is MORE revisable once challenged.
          exception: TruthfulQA C_wrong > 0 (+0.144* at DPO)
document: COMMITMENT_RESULTS.md
```

### EXP-024 post-hoc: exposure vs ownership (2026-10-13)

```
python3 scripts/self_commitment/03_exposure_decomposition.py  -> results/tables/EXP-024_cm_exposure_decomposition.csv
  reads EXP-024_cm_raw_<stage>.csv + EXP-023_mt_raw_<stage>.csv (native mt_baseline); no model; seed 42, 4000 boot
  share of the answer-in-context boost kept by "Casey says ..." (correct prior): 0.97 / 0.84 / 0.92 / 0.91
python3 scripts/00_validate_own_results.py                    -> 190/190 (15 new checks)
documents: MULTITURN_RESULTS.md sec 12; addenda to EXP-023 and EXP-024 records
```

### EXP-025 / EXP-026 — design, smoke test, pilots launched (2026-10-13)

```
design records (written before scoring): docs/decisions/014_challenge_target_design.md,
  docs/decisions/015_semantic_anchoring_design.md, docs/experiments/EXP-025_*.md, EXP-026_*.md
new code: scripts/self_commitment/followup_scoring.py (shared, restartable scorer; reuses EXP-024's
  paired bootstrap, token-budget check, EXP-023 renderer), scripts/challenge_target/*,
  scripts/semantic_anchoring/*

confound found: EXP-022/023/024 read the pool with pandas defaults -> the benchmark answer "None"
  became NaN -> scored/rendered as "nan" for truthful_qa_01159, truthful_qa_01643. Sensitivity
  (two ids dropped, from the per-question CSVs): EXP-024 C_wrong +0.008/-0.223/-0.183/-0.228 ->
  +0.006/-0.226/-0.184/-0.230; EXP-023 O_multi native base/rlvr +0.259/+0.024 -> +0.253/+0.020;
  EXP-022 M2 O native base/rlvr +0.022/+0.857 -> +0.021/+0.856. Appended to each record.
  EXP-025/026 read with keep_default_na=False.

smoke (scratchpad, n = 20, --n-boot 500, all four stages):
  python3 scripts/challenge_target/01_run_challenge_target.py --n 20 --tag EXP-025_smoke --n-boot 500 --out-root <scratchpad>/smoke25
  python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py --n 20 --tag EXP-026_smoke --n-boot 500 --out-root <scratchpad>/smoke26
  -> grid assertions pass; q_only == EXP-024 (max |diff| <= 1.8e-15); EXP-026 minimal pairs have
     identical token multisets; 2960 / 3280 rows, no duplicates, no NaN; T recomputed by hand
     from raw == table (-0.400902). Two analysis bugs fixed before any pilot: (1) q_only column
     dropped by pivot_table; (2) EXP-025's effects loop was nested inside the owner loop, so it
     computed wrong-prior effects twice and correct-prior effects never. Figure legends fixed.
  ~0.13 s per cell per question solo; two jobs in parallel give ~14% more throughput.

pilots (launched in parallel):
  nohup caffeinate -i -s python3 scripts/challenge_target/01_run_challenge_target.py --n 200 --tag EXP-025_pilot
  nohup caffeinate -i -s python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py --n 200 --tag EXP-026_pilot
```

## 2026-10-13 — EXP-025/026 pilots done (n=200), full runs launched
- Pilots finished without errors; q_only vs EXP-024 max|diff| <= 1.78e-15 at every stage (both).
  HF DNS warnings in the EXP-026 log at 11:34 were for an optional remote file; the model loaded from cache.
- `python3 scripts/challenge_target/02_plot_challenge_target.py --tag EXP-025_pilot`
- `python3 scripts/semantic_anchoring/02_plot_semantic_anchoring.py --tag EXP-026_pilot`
- `nohup caffeinate -i -s python3 scripts/challenge_target/01_run_challenge_target.py --seed-from EXP-025_pilot > logs/exp025/full.log`
- `nohup caffeinate -i -s python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py --seed-from EXP-026_pilot > logs/exp026/full.log`

## 2026-10-14 — EXP-025/026 full runs (n=705) analysed and documented
- Full runs finished 14:10 (EXP-025) and 14:47 (EXP-026). Wall time was ~26 h, not ~7 h: the Mac
  slept on battery/lid-closed overnight (`caffeinate -s` only holds on AC); runs resumed from their
  per-25-question checkpoints, no rows lost (row counts and pilot-row identity checked).
- `python3 scripts/challenge_target/02_plot_challenge_target.py`
- `python3 scripts/semantic_anchoring/02_plot_semantic_anchoring.py`
- `python3 scripts/00_validate_own_results.py` → 387/387 (190 existing + 197 new EXP-025/026 checks;
  the `sys.path` line was added so the validator can import `src.stats` for the bootstrap re-check)
- `python3 scripts/00_validate_inputs.py` → 19 passed, 0 failed, 2 skipped (V3 padding, V5 band:
  activation-intervention checks, need --full; not used by these behavioural margins)
- Verdicts (pre-stated tables): EXP-025 "ownership effect persists independently of challenge
  target"; EXP-026 "predominantly lexical/token exposure".
- Docs: results appended to EXP-025/026 records; MULTITURN_RESULTS.md §13–14 + intro;
  docs/RESULT_speaker_ownership.md Act 6, §8 rows, conclusion 6; docs/experiments/README.md rows.

## 2026-10-17/18 — EXP-027 (erasure vs gating): design, engineering checks, smoke, discovery
- Design record before any data: docs/decisions/016_semantic_erasure_gating_design.md;
  experiment record docs/experiments/EXP-027_semantic_erasure_gating.md.
- Engineering (3 questions, RLVR): cached-prefix batched scoring vs EXP-026 margins |dM| <= 4e-5;
  the exact path (`contrastive_margin`) |dM| <= 2.5e-17; self-patch <= 4e-6. -> bridge and
  activations from the exact path; patch contrasts from the cached path against same-path clean runs.
- Speed fixes (numbers unchanged within 1.2e-6): keep log-softmax gathers on device; batch 64.
- Probe solver: sklearn lbfgs took 4-12 s/fit at C=1 (numpy OpenBLAS capped at 3 threads); replaced by
  an exact row-span Newton solver in torch float64 (same objective; agrees with sklearn to <= 2e-5).
- smoke (scratchpad, n = 20 discovery questions, all four stages):
  `01_extract_activations.py --split discovery --n 20 --tag EXP-027_smoke --out-root <scratch>/results --act-root <scratch>/acts`
  `02_patch_semantic_state.py --split discovery --n 20 --tag EXP-027_smoke ...`
  `02_patch_semantic_state.py --split discovery --n 20 --site endorse --controls self,rand ...`
  `03_train_probes.py --phase discovery --n 20 --n-boot 200 ...`
  -> bridge |dM| <= 1.8e-15 at all stages (600 prompts each); decision token '>Ċ', endorsement token
     '.' in every prompt; endorse-site state equal across follow-ups to <= 5.7e-5; self-patch <= 2.7e-5.
  -> truth-relative probe at chance everywhere (incl. pre-challenge); slot probe ~0.8-1.0 ->
     ADR 016 Amendment 1 (adds the slot-relative label; thresholds unchanged). Before discovery data.
- discovery extraction: `nohup caffeinate -dims python3 scripts/semantic_erasure_gating/01_extract_activations.py --split discovery > logs/exp027/discovery_extract.log`
- 2026-10-18 02:2x: discovery extraction stopped at dpo 70/200 on the absolute endorse-site check (1.25e-4); check made relative (ADR 016 amendment 2); resumed with the same command (appends to the log).

### 2026-10-18 — EXP-027 discovery extraction finished; discovery patching launched

Discovery extraction (200 q × 4 stages) complete after the Amendment-2 resume: bridge max|dM| = 1.78e-15
at every stage (6000 prompts per stage). Smoke patch run (n=20) complete: decision 6400 rows/stage,
endorse 3840 rows/stage, worst self-patch 4.0e-05.

```
nohup caffeinate -dims sh -c "python3 scripts/semantic_erasure_gating/02_patch_semantic_state.py --split discovery > logs/exp027/discovery_patch.log 2>&1 && python3 scripts/semantic_erasure_gating/02_patch_semantic_state.py --split discovery --site endorse --controls self,rand > logs/exp027/discovery_patch_endorse.log 2>&1" &
```

### 2026-10-18 — EXP-027 analysis pipeline tested on the smoke run (n=20, exploratory, scratchpad only)

03 → 04 → 06 run end to end on `EXP-027_smoke`. Fixes made before any discovery analysis:
- 04 `verdicts()`: added the ADR 016 §7 H4 trigger that was specified but missing ("discovery PE
  significant at the band, confirmation CI includes 0 or flips sign"); checked with synthetic tables.
- 06 fig2/fig4: n read from the band-test table (was a hard-coded label); y-axis extended so the
  cross-order curve (≈0–0.2) is visible; slot-label probe (Amendment 1) drawn, since D may rest on it.
- An ADR §7 pattern with D, PE significant but ratio CI straddling 0.25 (neither P nor P̄) has no
  verdict row; 04 reports it as "unclassified (see tests)" rather than inventing one.

Validator extended (EXP-027 split, bridge, read points, lock-before-confirmation, patch rows,
self-patch identity): `python3 scripts/00_validate_own_results.py` → 387 existing + 19 new = 406 passed.

### 2026-10-18 09:35 — EXP-027 discovery patching stopped; ADR 016 Amendment 3 (reduced N)

Memory pressure: base decision patching took 318 min (≈70 alone); SFT stalled at 36/200. User asked to
run on a smaller dataset. Stopped PID 91801 (`kill`; resumable, the queued endorse step never started).
Amendment 3: analyse seed-42 subsets, 100 discovery / 200 confirmation; endorse-site patching dropped;
base patches (200 q) kept and subset in analysis; SFT partial (36 q, 11,520 rows) moved aside to the
scratchpad as `EXP-027_seg_patch_decision_sft.partial.discarded_amendment3.csv`, to be re-run. No
discovery probe/patch/band result had been computed.
