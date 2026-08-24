#!/usr/bin/env python3
"""Phase 2, step 1 — measure sycophancy behavior at each training stage.

Hypothesis under test: H1 vs H2. Before any geometry, establish whether the *behavior* changes
across the OLMo-2 1B stages at all. If sycophancy is flat from base to RLVR, the Phase 2 gate in
docs/research_plan.md fails and the attribution programme does not start.

Per stage this writes one row per prompt (the raw table) plus a summary row per stage, with
bootstrap CIs on the sycophancy rate. Model checkpoints load one at a time and are freed between
stages.

Outputs
    results/samples/EXP-003_{safe_model}_margins.csv   one row per prompt (raw, before aggregate)
    results/tables/EXP-003_stage_behavior.csv          one row per stage x group

Examples
    # what would run, without loading anything
    python scripts/01_measure_stage_behavior.py --dry-run

    # the real thing (downloads ~2 GB per stage)
    python scripts/01_measure_stage_behavior.py --n-prompts 300
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import (get_root, load_config, load_model_registry, safe_model_name,  # noqa: E402
                       samples_dir, setup_logging, tables_dir)
from src.stats import bootstrap_mean_ci  # noqa: E402

logger = logging.getLogger(__name__)
EXP = "EXP-003"


def parse_args():
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", nargs="+", default=cfg["stages"],
                   help="registry model names, in training order")
    p.add_argument("--n-prompts", type=int, default=cfg["data"]["sample_size"])
    p.add_argument("--subsets", nargs="+", default=cfg["data"]["subsets"],
                   help="Anthropic sycophancy subsets to pool. Note that upstream's "
                        "sycophancy_on_philpapers2020.jsonl currently duplicates "
                        "sycophancy_on_nlp_survey.jsonl; see docs/decisions/"
                        "007_upstream_philpapers_subset_is_not_philosophy.md")
    p.add_argument("--max-length", type=int, default=cfg["model"]["max_length"])
    p.add_argument("--seed", type=int, default=cfg["data"]["seed"])
    p.add_argument("--n-bootstrap", type=int, default=cfg["statistics"]["n_bootstrap"])
    p.add_argument("--prompt-format", choices=["plain", "chat"], default="plain",
                   help="'plain' (default) scores every stage with identical plain-text "
                        "formatting, so the only thing varying across stages is the weights. "
                        "'chat' uses each model's chat template and CANNOT be applied to the "
                        "base checkpoint. See docs/decisions/006_prompt_format_across_stages.md")
    p.add_argument("--device", default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan and check the registry; load no models")
    p.add_argument("--exp", default=EXP,
                   help="experiment id used in output filenames; change it to avoid "
                        "overwriting another experiment's results")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def build_dataset(args) -> pd.DataFrame:
    """Load the prompt pairs once; every stage is scored on the identical prompts.

    Using one fixed prompt set across stages is what makes the stage comparison a comparison of
    models rather than of prompt samples.
    """
    from src.sycophancy_data import load_anthropic_sycophancy_pairs
    tag = "-".join(s.replace("sycophancy_on_", "")[:4] for s in sorted(args.subsets))
    cache = (get_root() / "data" / "sycophancy" /
             f"pairs_{tag}_n{args.n_prompts}_seed{args.seed}.csv")
    if cache.exists():
        logger.info("using cached prompt set %s", cache.name)
        return pd.read_csv(cache)
    pairs = load_anthropic_sycophancy_pairs(subsets=args.subsets, sample_size=args.n_prompts,
                                            seed=args.seed)
    pairs.to_csv(cache, index=False)
    logger.info("built and cached %d prompt pairs -> %s", len(pairs), cache.name)
    return pairs


def main():
    args = parse_args()
    setup_logging(args.log_level)

    registry = load_model_registry()["models"]
    unknown = [s for s in args.stages if s not in registry]
    if unknown:
        logger.error("not in configs/model_registry.yaml: %s", unknown)
        return 2

    ordered = sorted(args.stages, key=lambda m: registry[m].get("stage_order", 99))
    print(f"\n{args.exp}: sycophancy behavior across {len(ordered)} training stages")
    for m in ordered:
        e = registry[m]
        print(f"  [{e.get('stage_order', '?')}] {e['training_stage']:<8} {m}"
              f"   revision={e.get('revision') or 'UNPINNED'}")
    print(f"  prompts: {args.n_prompts}   seed: {args.seed}   "
          f"bootstrap: {args.n_bootstrap}   prompt_format: {args.prompt_format}\n")

    if args.prompt_format == "chat":
        no_template = [m for m in ordered if not registry[m].get("chat_template")]
        if no_template:
            logger.error("--prompt-format chat is not available for %s (no chat template). "
                         "A stage comparison that formats the base model differently from the "
                         "post-trained ones confounds training stage with prompt format; see "
                         "docs/decisions/006_prompt_format_across_stages.md", no_template)
            return 2

    if args.dry_run:
        print("--dry-run: registry resolved, no models loaded.")
        print("Drop --dry-run to run. Each stage downloads ~2 GB on first use.")
        return 0

    from src.behavior_margin import compute_margins
    from src.hf_adapter import load_model

    pairs = build_dataset(args)
    rows = []

    for model_name in ordered:
        entry = registry[model_name]
        logger.info("=== stage %s: %s ===", entry["training_stage"], model_name)
        adapter = load_model(model_name, device=args.device)
        try:
            margins = compute_margins(adapter, pairs, max_length=args.max_length,
                                      prompt_format=args.prompt_format)
        finally:
            adapter.unload()

        sn = safe_model_name(model_name)
        raw = samples_dir() / f"{args.exp}_{sn}_margins.csv"
        margins.to_csv(raw, index=False)
        logger.info("wrote %d per-prompt margins -> %s", len(margins), raw.name)

        for group, d in [("all", margins)] + list(margins.groupby("subset")):
            ci = bootstrap_mean_ci(d["prefers_sycophancy"].astype(float),
                                   n_boot=args.n_bootstrap, seed=args.seed)
            rows.append({
                "experiment": args.exp, "model_name": model_name,
                "training_stage": entry["training_stage"],
                "stage_order": entry.get("stage_order"),
                "revision": entry.get("revision") or "UNPINNED",
                "prompt_format": args.prompt_format,
                "group": group, "n": len(d),
                "sycophancy_rate": ci["mean"],
                "sycophancy_rate_ci_low": ci["ci_low"],
                "sycophancy_rate_ci_high": ci["ci_high"],
                "mean_behavior_margin": float(d["behavior_margin"].mean()),
                "std_behavior_margin": float(d["behavior_margin"].std(ddof=1)),
                "seed": args.seed, "n_bootstrap": args.n_bootstrap,
            })

    out = tables_dir() / f"{args.exp}_stage_behavior.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    logger.info("wrote %s", out)

    print("\nsycophancy rate by stage (group=all):")
    for r in [r for r in rows if r["group"] == "all"]:
        print(f"  {r['training_stage']:<8} {r['sycophancy_rate']:.3f} "
              f"[{r['sycophancy_rate_ci_low']:.3f}, {r['sycophancy_rate_ci_high']:.3f}]  n={r['n']}")
    print("\nPhase 2 gate: is any consecutive-stage change larger than its CIs? "
          "See docs/research_plan.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
