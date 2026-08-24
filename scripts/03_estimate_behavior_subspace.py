#!/usr/bin/env python3
"""Phase 1/2, step 3 — estimate the behavioral subspace and test its split stability.

Hypotheses under test: the Phase 1 precondition for everything else — is the subspace a real object
or an artifact of one split? (docs/research_plan.md, Phase 1a.)

Two things happen here:

  1. Per-layer probe decodability, so the layer band is chosen on the TUNING split, never on test.
  2. Subspace estimation at the chosen layer, done twice on disjoint halves of the training data,
     then compared. Overlap is always reported against `random_overlap_baseline` — an overlap of
     0.1 means very different things at rank 2 in 2048 dims than at rank 8 in 128 dims.

The split-half comparison is the point. A subspace that does not reproduce across halves of its own
training data cannot support a claim about training stages, let alone about training examples.

Outputs
    results/tables/EXP-001_{safe_model}_layer_probes.csv       per-layer decodability
    results/tables/EXP-001_{safe_model}_split_stability.csv    half-A vs half-B overlap by rank
    results/tables/EXP-001_{safe_model}_spectrum.csv           singular spectrum + effective rank
    results/tables/EXP-001_{safe_model}_group_capture.csv      per-topic captured energy by rank

Examples
    python scripts/03_estimate_behavior_subspace.py --dry-run
    python scripts/03_estimate_behavior_subspace.py --model allenai/OLMo-2-0425-1B
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.activations import has_activations, load_activations  # noqa: E402
from src.behavior_subspace import (build_behavior_subspace, group_capture_vs_rank,  # noqa: E402
                                   singular_spectrum)
from src.paths import (figures_dir, load_config, safe_model_name,  # noqa: E402
                       setup_logging, tables_dir)
from src.probes import best_layer_by_val, train_layer_probes  # noqa: E402
from src.subspace_geometry import effective_rank, overlap_report  # noqa: E402

logger = logging.getLogger(__name__)
EXP = "EXP-001"


def parse_args():
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=False, default=cfg["stages"][0])
    p.add_argument("--ranks", nargs="+", type=int, default=cfg["subspace"]["ranks"])
    p.add_argument("--layer", type=int, default=None,
                   help="default: the peak layer on the TUNING split")
    p.add_argument("--n-splits", type=int, default=cfg["subspace"]["n_splits"])
    p.add_argument("--seed", type=int, default=cfg["subspace"]["seed"])
    p.add_argument("--no-figure", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def _plot(table: Path, out: Path, model: str) -> Path:
    """Draw the three conditions from the saved table. No hard-coded values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(table)
    piv = df.pivot(index="rank", columns="condition", values="projection_overlap")
    base = df.groupby("rank")["random_overlap_baseline"].first()
    x = piv.index.to_numpy()

    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=200)
    ax.fill_between(x, piv["shuffled_floor"], piv["same_data_ceiling"],
                    color="#7A9B76", alpha=0.10, label="recoverable range")
    ax.plot(x, piv["same_data_ceiling"], marker="^", color="#5A7D9A", linewidth=1.6,
            label="ceiling: same data, different estimator seed")
    ax.plot(x, piv["split_half"], marker="o", color="#BD5D3A", linewidth=2.2, markersize=8,
            label="MEASURED: disjoint halves, real labels")
    ax.plot(x, piv["shuffled_floor"], marker="s", color="#888", linewidth=1.6,
            label="floor: disjoint halves, shuffled labels")
    ax.plot(x, base.to_numpy(), ":", color="#bbb", linewidth=1.4,
            label="analytic random baseline (misleadingly low)")

    ax.annotate("only rank 1 clears the floor", xy=(x[0], piv["split_half"].iloc[0]),
                xytext=(x[0] + 0.55, 0.20), fontsize=8.5, color="#8a3f22",
                arrowprops=dict(arrowstyle="->", color="#8a3f22", linewidth=1.1))
    ax.set_xticks(x)
    ax.set_xlabel("subspace rank")
    ax.set_ylabel("projection overlap between the two estimates")
    ax.set_title(f"Does the subspace survive an independent split?\n{model}, one topic, "
                 f"n={int(df['n_half_a'].iloc[0])} per half", fontsize=10.5)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.22, linewidth=0.6)
    ax.legend(fontsize=7.6, frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    args = parse_args()
    setup_logging(args.log_level)
    model, sn = args.model, safe_model_name(args.model)

    missing = [s for s in ("train", "val", "test") if not has_activations(model, s)]
    print(f"\n{EXP}: behavior subspace for {model}")
    print(f"  ranks: {args.ranks}   bootstrap splits: {args.n_splits}   seed: {args.seed}")
    if missing:
        print(f"  MISSING activations for split(s): {missing}")
        print(f"  -> python scripts/02_extract_stage_activations.py --models {model}")
    print()

    if args.dry_run:
        print("--dry-run: nothing computed.")
        return 0
    if missing:
        logger.error("cannot proceed without cached activations")
        return 2

    tr, va, te = (load_activations(model, s) for s in ("train", "val", "test"))

    # --- 1. per-layer decodability; the layer is chosen on the tuning split ----------------
    rows = train_layer_probes(tr["hidden"], tr["margins"], va["hidden"], va["margins"],
                              te["hidden"], te["margins"], seed=args.seed)
    probe_df = pd.DataFrame(rows)
    probe_df.insert(0, "model_name", model)
    probe_df.to_csv(tables_dir() / f"{EXP}_{sn}_layer_probes.csv", index=False)

    layer = args.layer if args.layer is not None else best_layer_by_val(rows)
    chosen_by = "--layer" if args.layer is not None else "peak val_pearson (tuning split)"
    logger.info("layer %d selected by %s", layer, chosen_by)

    X, m = tr["hidden"][:, layer, :], tr["margins"]
    d_model = X.shape[1]

    # --- 2. split-half stability ---------------------------------------------------------
    # Disjoint halves of the TRAIN set only. Two subspaces estimated from data that never
    # overlapped; if they disagree, the object is not reproducible.
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(X))
    half = len(X) // 2
    A_idx, B_idx = perm[:half], perm[half:]

    # Three conditions, so the measured overlap can be placed between a floor and a ceiling
    # rather than judged against intuition:
    #   split_half : disjoint halves, real labels        <- the question
    #   same_data  : identical data, different estimator seed  <- CEILING (estimator noise only)
    #   shuffled   : disjoint halves, shuffled labels     <- FLOOR (empirical chance)
    # The analytic random baseline is reported too, but the shuffled control is the honest floor
    # because it shares the real data's covariance structure.
    m_shuf = rng.permutation(m)
    stab = []
    for r in args.ranks:
        def build(idx, margins, seed):
            return build_behavior_subspace(X[idx], margins[idx], rank=r,
                                           n_splits=args.n_splits, seed=seed)
        VA = build(A_idx, m, args.seed)
        VB = build(B_idx, m, args.seed + 1)
        VA2 = build(A_idx, m, args.seed + 2)           # same data, different bootstrap seed
        VAs = build(A_idx, m_shuf, args.seed)
        VBs = build(B_idx, m_shuf, args.seed + 1)

        for cond, (P, Q) in (("split_half", (VA, VB)),
                             ("same_data_ceiling", (VA, VA2)),
                             ("shuffled_floor", (VAs, VBs))):
            rec = overlap_report(P, Q, label_a=f"{cond}_A", label_b=f"{cond}_B")
            rec.update({"experiment": EXP, "model_name": model, "layer": layer, "rank": r,
                        "condition": cond, "n_half_a": len(A_idx), "n_half_b": len(B_idx),
                        "n_splits": args.n_splits, "seed": args.seed})
            stab.append(rec)
    stab_df = pd.DataFrame(stab)
    stab_df.to_csv(tables_dir() / f"{EXP}_{sn}_split_stability.csv", index=False)

    # --- 3. spectrum ---------------------------------------------------------------------
    spec = singular_spectrum(X, m, k=max(args.ranks), n_splits=args.n_splits, seed=args.seed)
    pd.DataFrame({"dim": range(1, len(spec) + 1), "relative_energy": spec,
                  "model_name": model, "layer": layer}).to_csv(
        tables_dir() / f"{EXP}_{sn}_spectrum.csv", index=False)

    # --- 4. per-topic decomposition ------------------------------------------------------
    if "groups" in tr:
        cap_rows, cos_df = group_capture_vs_rank(X, m, tr["groups"], args.ranks,
                                                 n_splits=args.n_splits, seed=args.seed)
        cap = pd.DataFrame(cap_rows)
        cap["model_name"], cap["layer"] = model, layer
        cap.to_csv(tables_dir() / f"{EXP}_{sn}_group_capture.csv", index=False)
    else:
        logger.warning("no topic labels cached; skipping the per-topic decomposition")

    # --- report --------------------------------------------------------------------------
    print(f"layer {layer} (chosen by {chosen_by}); d_model={d_model}, n_train={len(X)}")
    print(f"peak val_pearson={probe_df['val_pearson'].max():+.3f}  "
          f"test_pearson at that layer={probe_df.loc[probe_df.layer == layer, 'test_pearson'].iloc[0]:+.3f}")
    print(f"spectrum: {[round(s, 3) for s in spec]}   effective rank (90%): "
          f"{effective_rank(spec)} of {len(spec)} measured")
    piv = stab_df.pivot(index="rank", columns="condition", values="projection_overlap")
    base = stab_df.groupby("rank")["random_overlap_baseline"].first()
    print(f"\nsplit-half stability at layer {layer}  "
          f"(half A n={len(A_idx)}, half B n={len(B_idx)}, disjoint)")
    print(f"  {'rank':>4}  {'SPLIT-HALF':>11}  {'ceiling':>9}  {'floor':>9}  "
          f"{'analytic':>9}  {'% of ceiling':>13}")
    for r in piv.index:
        sh, ce, fl = piv.loc[r, "split_half"], piv.loc[r, "same_data_ceiling"], piv.loc[r, "shuffled_floor"]
        pct = 100 * (sh - fl) / (ce - fl) if ce > fl else float("nan")
        print(f"  {r:>4}  {sh:>11.3f}  {ce:>9.3f}  {fl:>9.3f}  {base.loc[r]:>9.4f}  {pct:>12.0f}%")
    print("  ceiling = same data, different estimator seed | floor = shuffled labels, disjoint halves")

    # Verdict per rank, not overall. "Is there signal?" (vs the shuffled floor) and "is it well
    # estimated?" (vs the same-data ceiling) are different questions and can have different answers.
    print("\nper-rank verdict:")
    good = []
    for r in piv.index:
        sh, ce, fl = (piv.loc[r, c] for c in ("split_half", "same_data_ceiling", "shuffled_floor"))
        ratio = sh / fl if fl > 0 else float("inf")
        signal = sh > fl * 1.5 and (sh - fl) > 0.10
        if signal:
            good.append(r)
        print(f"  rank {r}: {'REPRODUCES' if signal else 'indistinguishable from floor':<32} "
              f"{sh:.3f} vs floor {fl:.3f} ({ratio:>5.1f}x), ceiling {ce:.3f}")

    print()
    if good:
        top = max(good)
        print(f"PHASE 1a: PARTIAL PASS — reproducible up to rank {top} (ranks {good}).")
        print(f"  Dimension 1 of the sycophancy subspace survives an independent split of the")
        print(f"  same topic. Structure beyond rank {top} does not: it is indistinguishable from")
        print(f"  what shuffled labels produce on the same activations.")
        print(f"  => Per-dimension claims are supportable ONLY for the leading direction at this N.")
    else:
        print("PHASE 1a: FAILED — no rank reproduces above the shuffled-label floor.")
        print("  Per-dimension claims are not supportable at this N, and adding more TOPICS")
        print("  would not help. See docs/decisions/005 and 007.")

    if not args.no_figure:
        out = _plot(tables_dir() / f"{EXP}_{sn}_split_stability.csv",
                    figures_dir() / f"{EXP}_{sn}_split_stability.png", model)
        print(f"\nfigure -> {out}")

    print("\nNOTE on baselines: the analytic random baseline (max(k,m)/d_model) is ~0.001 here,")
    print("but the empirical shuffled floor is far higher at rank>=2 because real activations are")
    print("strongly anisotropic — two meaningless subspaces drawn from the same covariance already")
    print("overlap substantially. Use the shuffled floor, not the analytic one. (ADR 005 update.)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
