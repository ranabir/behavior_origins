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
from src.paths import load_config, safe_model_name, setup_logging, tables_dir  # noqa: E402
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
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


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

    stab = []
    for r in args.ranks:
        VA = build_behavior_subspace(X[A_idx], m[A_idx], rank=r,
                                     n_splits=args.n_splits, seed=args.seed)
        VB = build_behavior_subspace(X[B_idx], m[B_idx], rank=r,
                                     n_splits=args.n_splits, seed=args.seed + 1)
        rec = overlap_report(VA, VB, label_a="train_half_A", label_b="train_half_B")
        rec.update({"experiment": EXP, "model_name": model, "layer": layer, "rank": r,
                    "n_half_a": len(A_idx), "n_half_b": len(B_idx), "seed": args.seed})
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
    print("\nsplit-half stability (train half A vs half B):")
    print(f"  {'rank':>4}  {'overlap':>8}  {'baseline':>9}  {'x base':>7}  {'θ1°':>6}  {'θmax°':>6}")
    for r in stab:
        print(f"  {r['rank']:>4}  {r['projection_overlap']:>8.3f}  "
              f"{r['random_overlap_baseline']:>9.4f}  {r['overlap_over_baseline']:>7.1f}  "
              f"{r['first_principal_angle_deg']:>6.1f}  {r['max_principal_angle_deg']:>6.1f}")
    print("\nPhase 1a criterion: overlap at the operating rank must clearly exceed the random "
          "baseline. See docs/research_plan.md and docs/decisions/002.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
