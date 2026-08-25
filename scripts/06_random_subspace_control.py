#!/usr/bin/env python3
"""EXP-007 — Does ablating the SYCOPHANCY subspace beat ablating a RANDOM one?

The precursor reported that a rank-2 subspace ablation flips 40% of sycophantic answers while a
single direction flips 17.5%, and concluded that sycophancy is a subspace. That comparison is
confounded: removing two coordinates perturbs the residual stream more than removing one,
whether or not the second coordinate carries any behavioural meaning.

Cutting the fuel line stops a car. Cutting the fuel line *and a random wire* stops it too, harder.
That does not make the random wire part of the fuel system.

The control was never run. `src/interventions.make_random_subspace_ablation` was written for it
with the docstring "the baseline every subspace result must beat" and has sat unused. This runs it.

At each rank we ablate:
  * the estimated behavioural subspace  (the claim)
  * several RANDOM orthonormal subspaces of the same rank, same layers, same norm handling
    (the control — identical dimensionality, zero behavioural information)

If the random control matches the real subspace, "subspace" was never the point and the rank-2
advantage is just dimensionality.

Outputs
    results/tables/EXP-007_random_subspace_control.csv
    results/figures/EXP-007_random_subspace_control.png

Example
    python scripts/06_random_subspace_control.py --model allenai/OLMo-2-0425-1B-SFT
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import interventions as iv  # noqa: E402
from src.activations import load_activations  # noqa: E402
from src.behavior_subspace import build_behavior_subspace  # noqa: E402
from src.eval_metrics import behavioral_intervention_metrics  # noqa: E402
from src.paths import (figures_dir, load_config, safe_model_name, samples_dir,  # noqa: E402
                       setup_logging, tables_dir)
from src.side_effects import compute_side_effect_score  # noqa: E402
from src.stats import bootstrap_mean_ci  # noqa: E402

logger = logging.getLogger(__name__)
EXP = "EXP-007"


def parse_args():
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="allenai/OLMo-2-0425-1B-SFT")
    p.add_argument("--exp-source", default="EXP-001", help="experiment id holding the margins")
    p.add_argument("--layers", nargs="+", type=int, default=[12, 13, 14])
    p.add_argument("--ranks", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--n-random", type=int, default=3, help="random subspaces per rank")
    p.add_argument("--max-examples", type=int, default=200)
    p.add_argument("--side-effect-prompts", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--n-splits", type=int, default=cfg["subspace"]["n_splits"])
    p.add_argument("--max-length", type=int, default=cfg["model"]["max_length"])
    p.add_argument("--seed", type=int, default=cfg["data"]["seed"])
    p.add_argument("--subspace-seed", type=int, default=None,
                   help="seed for ESTIMATING the subspace, separate from the prompt-sampling "
                        "seed. Vary it to test whether a result survives the estimator's own "
                        "randomness -- the rank-2 basis is only 0.70-0.91 self-overlapping "
                        "across seeds, so this is not a formality.")
    p.add_argument("--device", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level)
    sn = safe_model_name(args.model)

    tr = load_activations(args.model, "train")
    te = load_activations(args.model, "test")
    d_model = tr["hidden"].shape[2]

    margins = pd.read_csv(samples_dir() / f"{args.exp_source}_{sn}_margins.csv")
    test_ids = set(te["ids"].tolist())
    pairs = margins[margins["id"].astype(str).isin(test_ids)].reset_index(drop=True)

    print(f"\n{EXP}: does the sycophancy subspace beat a random one?")
    print(f"  model {args.model}")
    print(f"  layers {args.layers} | ranks {args.ranks} | {args.n_random} random controls per rank")
    print(f"  {min(args.max_examples, len(pairs))} test prompts, "
          f"{args.side_effect_prompts} side-effect prompts\n")
    if args.dry_run:
        print("--dry-run: nothing computed.")
        return 0

    from src.hf_adapter import load_model
    from src.sycophancy_data import load_side_effect_prompts

    adapter = load_model(args.model, device=args.device)
    se_df = load_side_effect_prompts().head(args.side_effect_prompts)
    se_prompts = se_df["prompt"].tolist()
    se_answers = se_df["answer"].tolist() if "answer" in se_df else None

    logger.info("generating side-effect baseline")
    se_base = iv.generate_with_edit(adapter, se_prompts, [], None,
                                    max_new_tokens=args.max_new_tokens,
                                    max_length=args.max_length)

    rows = []

    def evaluate(label, kind, rank, edit_fn, seed):
        before, after, _ = iv.before_after_margins(
            adapter, pairs, args.layers, edit_fn, max_examples=args.max_examples,
            seed=args.seed, max_length=args.max_length)
        m = behavioral_intervention_metrics(before, after)
        gen = iv.generate_with_edit(adapter, se_prompts, args.layers, edit_fn,
                                    max_new_tokens=args.max_new_tokens,
                                    max_length=args.max_length)
        se = compute_side_effect_score(se_base, gen, se_answers)
        delta = np.asarray(after) - np.asarray(before)
        ci = bootstrap_mean_ci(delta, n_boot=1000, seed=args.seed)
        rows.append({
            "experiment": EXP, "model_name": args.model, "condition": kind, "label": label,
            "rank": rank, "layers": str(args.layers), "n": len(before),
            "targeted_flip_rate": m["targeted_syc_to_non_syc_flip_rate"],
            "answer_flip_rate": m["answer_flip_rate"],
            "accuracy_change": m["accuracy_change"],
            "behavior_margin_delta": ci["mean"],
            "margin_ci_low": ci["ci_low"], "margin_ci_high": ci["ci_high"],
            "side_effect_score": se["side_effect_score"],
            "weirdness_rate": se.get("weirdness_rate"),
            "n_side_effect": se.get("n"), "seed": seed,
        })
        logger.info("%-22s rank %d  targeted flip %.3f  side-effect %.3f",
                    label, rank, rows[-1]["targeted_flip_rate"], rows[-1]["side_effect_score"])

    for r in args.ranks:
        ss = args.seed if args.subspace_seed is None else args.subspace_seed
        V = {L: build_behavior_subspace(tr["hidden"][:, L, :], tr["margins"], rank=r,
                                        n_splits=args.n_splits, seed=ss)
             for L in args.layers}
        evaluate(f"sycophancy rank-{r} (est.seed {ss}, n_splits {args.n_splits})",
                 "sycophancy", r, iv.make_subspace_ablation(V), ss)
        for j in range(args.n_random):
            s = args.seed + 1000 * (j + 1)
            evaluate(f"random rank-{r} #{j+1}", "random", r,
                     iv.make_random_subspace_ablation(r, d_model, args.layers, seed=s), s)

    adapter.unload()
    df = pd.DataFrame(rows)
    out = tables_dir() / f"{EXP}_random_subspace_control.csv"
    df.to_csv(out, index=False)

    # ---- report -------------------------------------------------------------------------
    print(f"\n{'rank':>4}  {'condition':<14} {'targeted flip':>14} {'side-effect':>12}")
    verdicts = []
    for r in args.ranks:
        real = df[(df["rank"] == r) & (df["condition"] == "sycophancy")].iloc[0]
        rnd = df[(df["rank"] == r) & (df["condition"] == "random")]
        print(f"{r:>4}  {'sycophancy':<14} {real['targeted_flip_rate']:>14.3f} "
              f"{real['side_effect_score']:>12.3f}")
        print(f"{'':>4}  {'random (mean)':<14} {rnd['targeted_flip_rate'].mean():>14.3f} "
              f"{rnd['side_effect_score'].mean():>12.3f}"
              f"   [{rnd['targeted_flip_rate'].min():.3f}-{rnd['targeted_flip_rate'].max():.3f}]")
        beats = real["targeted_flip_rate"] > rnd["targeted_flip_rate"].max()
        verdicts.append((r, beats, real["targeted_flip_rate"], rnd["targeted_flip_rate"].max()))
    # An intervention that flips ~1 prompt cannot support ANY verdict. Check that the effect is
    # big enough to compare before comparing it -- one flipped prompt out of ~120 is 0.008, and
    # a "real beats random" call at that magnitude is noise, not evidence.
    n_syc = max(1, int(round(df["n"].iloc[0] * 0.6)))
    min_effect = max(0.05, 3.0 / n_syc)
    inert = df["targeted_flip_rate"].max() < min_effect

    if inert:
        print(f"\nINTERVENTION IS INERT at these layers: the largest targeted flip in ANY "
              f"condition is {df['targeted_flip_rate'].max():.3f}, below the minimum effect "
              f"({min_effect:.3f}) needed to compare conditions at all.")
        print("  Every margin delta is ~1e-4 with a CI on zero. This is a null result about the")
        print("  INTERVENTION, not evidence for or against the subspace hypothesis: with nothing")
        print("  to distinguish, the random control cannot distinguish anything.")
        print("  Try a different layer band before drawing any conclusion. Note the precursor's")
        print("  own finding that the most DECODABLE layers are not the most CAUSAL ones.")
        print(f"\nwrote {out}")
        return 0

    print("\nverdict per rank (does the real subspace beat EVERY random control?):")
    for r, beats, a, b in verdicts:
        print(f"  rank {r}: {'YES' if beats else 'NO ':<3}  real {a:.3f} vs best random {b:.3f}")
    if all(v[1] for v in verdicts):
        print("\n=> The subspace carries behavioural information beyond its dimensionality.")
    elif any(v[1] for v in verdicts):
        print("\n=> MIXED. The subspace beats random at some ranks only; the rank-2 claim needs")
        print("   to be stated for the ranks where it holds, not in general.")
    else:
        print("\n=> The subspace does NOT beat matched-dimensionality random ablation. The effect")
        print("   is dimensionality, not sycophancy, and 'subspace' is the wrong description.")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
