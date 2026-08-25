#!/usr/bin/env python3
"""Phase 2, step 4 — compare behavioral subspaces across training stages.

Hypotheses under test: **H1 vs H2** — the central question of Phase 2.

  H1 (pre-existing geometry / persona selection) predicts HIGH overlap between consecutive stages
     together with rising behavioral expression: the directions were already there, training turned
     them up.
  H2 (training-created geometry) predicts LOW overlap somewhere, rotation, and a rising effective
     rank: training built something new.

The two are distinguished by reporting overlap AND magnitude. A stage pair can share geometry
exactly while the projection magnitude along it grows by an order of magnitude — that pattern IS
H1, and reporting overlap alone would hide it (docs/decisions/002).

Every overlap is reported against `random_overlap_baseline = max(k,m)/d_model`, and against a
seed-shuffle control: the same estimator run on margin-shuffled labels. If the shuffled control
overlaps as well as the real one, the "subspace" is an artifact of the estimator, not the behavior.

Requires scripts/02 for every stage compared. Comparing stages requires the same d_model — this is
checked, not assumed.

Outputs
    results/tables/EXP-004_stage_subspace_overlap.csv   every stage pair x rank
    results/figures/EXP-004_stage_principal_angles.png  drawn FROM that table

Examples
    python scripts/04_compare_stage_subspaces.py --dry-run
    python scripts/04_compare_stage_subspaces.py --rank 2
"""
import argparse
import logging
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.activations import has_activations, load_activations, load_metadata  # noqa: E402
from src.lineage import assert_same_lineage  # noqa: E402
from src.behavior_subspace import build_behavior_subspace, singular_spectrum  # noqa: E402
from src.paths import (figures_dir, load_config, load_model_registry,  # noqa: E402
                       setup_logging, tables_dir)
from src.subspace_geometry import effective_rank, overlap_report, principal_angles_deg  # noqa: E402

logger = logging.getLogger(__name__)
EXP = "EXP-004"


def parse_args():
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", nargs="+", default=cfg["stages"])
    p.add_argument("--ranks", nargs="+", type=int, default=[1, 2, 3, 5, 8])
    p.add_argument("--layer", type=int, default=None,
                   help="layer index to compare at; default: the middle layer of each model")
    p.add_argument("--n-splits", type=int, default=cfg["subspace"]["n_splits"])
    p.add_argument("--seed", type=int, default=cfg["subspace"]["seed"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-figure", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def plot_from_table(table_path: Path, out: Path) -> Path:
    """Draw principal angles from the saved table. Loads a CSV — never hard-coded values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(table_path)
    consec = df[df["is_consecutive"] & (df["condition"] == "own_labels")]
    floor = df[df["is_consecutive"] & (df["condition"] == "shuffled_floor")]
    if consec.empty:
        logger.warning("no consecutive real stage pairs in %s; no figure drawn", table_path.name)
        return out

    # Plot pairs in TRAINING order, not the alphabetical order groupby returns.
    order = consec.drop_duplicates("pair").sort_values("stage_order_a")["pair"].tolist()
    ranks = sorted(consec["rank"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=200)
    for pair in order:
        d = consec[consec["pair"] == pair].sort_values("rank")
        ax1.plot(d["rank"], d["projection_overlap"], marker="o", label=pair, linewidth=1.6)
    fl = floor.groupby("rank")["projection_overlap"].max().sort_index()
    ax1.plot(fl.index, fl.values, "--", color="#888", linewidth=1.4,
             label="empirical floor (shuffled labels)")
    ax1.set_xlabel("subspace rank"); ax1.set_ylabel("projection overlap")
    ax1.set_title("Consecutive-stage subspace overlap", fontsize=10.5)
    ax1.set_ylim(-0.03, 1.03); ax1.grid(alpha=0.25, linewidth=0.6)
    ax1.legend(fontsize=7.5, frameon=False)

    for pair in order:
        d = consec[consec["pair"] == pair].sort_values("rank")
        ax2.plot(d["rank"], d["mean_principal_angle_deg"], marker="s", label=pair, linewidth=1.6)
    ax2.axhline(90, ls=":", color="#999", linewidth=1.1)
    ax2.text(0.02, 0.955, "orthogonal (no shared geometry)", transform=ax2.transAxes,
             fontsize=7.5, ha="left", va="top", color="#777")
    ax2.set_xlabel("subspace rank"); ax2.set_ylabel("mean principal angle (deg)")
    ax2.set_title("How far the geometry rotates", fontsize=10.5)
    ax2.set_ylim(0, 99); ax2.grid(alpha=0.25, linewidth=0.6)

    for ax in (ax1, ax2):
        ax.set_xticks(ranks)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("H1 (high overlap, geometry preserved) vs H2 (rotation, new dimensions)",
                 fontsize=9, y=1.0, color="#555")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    args = parse_args()
    setup_logging(args.log_level)
    registry = load_model_registry()["models"]

    unknown = [s for s in args.stages if s not in registry]
    if unknown:
        logger.error("not in configs/model_registry.yaml: %s", unknown)
        return 2
    stages = sorted(args.stages, key=lambda m: registry[m].get("stage_order", 99))

    missing = [s for s in stages if not has_activations(s, "train")]
    print(f"\n{EXP}: cross-stage subspace geometry")
    print(f"  stages: {[registry[s]['training_stage'] for s in stages]}")
    print(f"  ranks: {args.ranks}   pairs: {len(list(combinations(stages, 2)))}")
    if missing:
        print(f"  MISSING train activations for: {missing}")
        print(f"  -> python scripts/02_extract_stage_activations.py --models {' '.join(missing)}")
    print()

    if args.dry_run:
        print("--dry-run: nothing computed.")
        return 0
    if missing:
        return 2

    # A cross-stage geometry comparison is only meaningful if the checkpoints are actually in one
    # fine-tuning lineage. They were not, once (ADR 008), and three experiments were reported on
    # it. This now fails loudly instead.
    fps = {s: load_metadata(s, "train").get("weight_fingerprint") for s in stages}
    try:
        cos = assert_same_lineage(fps)
        for n, c in cos.items():
            logger.info("lineage OK: %s vs %s, weight cosine %.4f", stages[0], n, c)
    except ValueError as e:
        logger.error("%s", e)
        return 2

    # Build one subspace per (stage, rank), plus a shuffled-label control per stage.
    data, spaces, controls, fixed, spectra = {}, {}, {}, {}, {}
    rng = np.random.default_rng(args.seed)

    # Each stage's own margins define that stage's own sycophancy axis -- but the labels THEMSELVES
    # change across stages (EXP-003: 73 prompts flip base->SFT), so a rotation measured this way
    # could be a label artifact rather than moved geometry. The `fixed_labels` condition re-estimates
    # every stage's subspace from the SAME label set (the earliest stage's), which holds the
    # distinction constant and lets only the representation vary.
    ref_margins = load_activations(stages[0], "train")["margins"]

    for s in stages:
        a = load_activations(s, "train")
        layer = args.layer if args.layer is not None else a["hidden"].shape[1] // 2
        X, m = a["hidden"][:, layer, :], a["margins"]
        if len(m) != len(ref_margins):
            logger.error("%s has %d train rows but %s has %d — not comparable",
                         s, len(m), stages[0], len(ref_margins))
            return 2
        data[s] = {"layer": layer, "d_model": X.shape[1], "n": len(X),
                   "label_agreement_with_ref": float(((m > 0) == (ref_margins > 0)).mean())}
        m_shuf = rng.permutation(m)
        for r in args.ranks:
            spaces[(s, r)] = build_behavior_subspace(X, m, rank=r, n_splits=args.n_splits,
                                                     seed=args.seed)
            controls[(s, r)] = build_behavior_subspace(X, m_shuf, rank=r, n_splits=args.n_splits,
                                                       seed=args.seed)
            fixed[(s, r)] = build_behavior_subspace(X, ref_margins, rank=r,
                                                    n_splits=args.n_splits, seed=args.seed)
        spectra[s] = singular_spectrum(X, m, k=max(args.ranks), n_splits=args.n_splits,
                                       seed=args.seed)
        # magnitude along the rank-1 direction: H1 predicts this grows while geometry holds
        v = spaces[(s, args.ranks[0])][0]
        data[s]["mean_abs_projection"] = float(np.abs(X @ v).mean())

    dims = {s: data[s]["d_model"] for s in stages}
    if len(set(dims.values())) > 1:
        logger.error("stages have different d_model %s — subspaces are not comparable", dims)
        return 2

    rows = []
    for a, b in combinations(stages, 2):
        oa, ob = registry[a].get("stage_order", 0), registry[b].get("stage_order", 0)
        for r in args.ranks:
            for cond, (A, B) in (("own_labels", (spaces[(a, r)], spaces[(b, r)])),
                                 ("shuffled_floor", (controls[(a, r)], controls[(b, r)])),
                                 ("fixed_labels", (fixed[(a, r)], fixed[(b, r)]))):
                is_control = cond == "shuffled_floor"
                rec = overlap_report(A, B, label_a=registry[a]["training_stage"],
                                     label_b=registry[b]["training_stage"])
                rec.update({
                    "experiment": EXP, "rank": r, "condition": cond,
                    "pair": f"{registry[a]['training_stage']}→{registry[b]['training_stage']}",
                    "model_a": a, "model_b": b,
                    "stage_order_a": oa, "stage_order_b": ob,
                    "is_consecutive": abs(oa - ob) == 1,
                    "is_control": is_control,
                    "layer_a": data[a]["layer"], "layer_b": data[b]["layer"],
                    "n_a": data[a]["n"], "n_b": data[b]["n"],
                    "mean_abs_projection_a": data[a]["mean_abs_projection"],
                    "mean_abs_projection_b": data[b]["mean_abs_projection"],
                    "label_agreement_a": data[a]["label_agreement_with_ref"],
                    "label_agreement_b": data[b]["label_agreement_with_ref"],
                    "effective_rank_a": effective_rank(spectra[a]),
                    "effective_rank_b": effective_rank(spectra[b]),
                    "seed": args.seed, "n_splits": args.n_splits,
                })
                rows.append(rec)

    table = tables_dir() / f"{EXP}_stage_subspace_overlap.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    logger.info("wrote %s", table)

    def get(pair, r, cond):
        return next(x for x in rows if x["pair"] == pair and x["rank"] == r
                    and x["condition"] == cond)

    print("consecutive stage pairs — overlap of the estimated subspaces")
    print("  EXP-001 showed only rank 1 reproduces across data splits; read rank 1 first.")
    print(f"\n  {'pair':<14} {'rank':>4} {'own-labels':>11} {'fixed-labels':>13} "
          f"{'shuffled':>9} {'x floor':>8} {'mean θ°':>8}")
    for a, b in zip(stages, stages[1:]):
        pair = f"{registry[a]['training_stage']}→{registry[b]['training_stage']}"
        for r in args.ranks:
            own, fix, ctl = (get(pair, r, c) for c in ("own_labels", "fixed_labels", "shuffled_floor"))
            ratio = own["projection_overlap"] / ctl["projection_overlap"] if ctl["projection_overlap"] > 0 else float("inf")
            mark = " <" if r == 1 else ""
            print(f"  {pair:<14} {r:>4} {own['projection_overlap']:>11.3f} "
                  f"{fix['projection_overlap']:>13.3f} {ctl['projection_overlap']:>9.3f} "
                  f"{ratio:>8.1f} {own['mean_principal_angle_deg']:>8.1f}{mark}")

    print("\nmagnitude along the rank-1 direction (H1: geometry held, magnitude grows):")
    for s in stages:
        print(f"  {registry[s]['training_stage']:<8} mean|proj| = {data[s]['mean_abs_projection']:.4f}"
              f"   effective rank = {effective_rank(spectra[s])}")

    if not args.no_figure:
        out = plot_from_table(table, figures_dir() / f"{EXP}_stage_principal_angles.png")
        print(f"\nfigure -> {out}")
    r1 = args.ranks[0]
    print(f"\nH1 vs H2 at rank {r1}:")
    for a, b in zip(stages, stages[1:]):
        pair = f"{registry[a]['training_stage']}→{registry[b]['training_stage']}"
        own, ctl = get(pair, r1, "own_labels"), get(pair, r1, "shuffled_floor")
        ov, fl = own["projection_overlap"], ctl["projection_overlap"]
        ma, mb = own["mean_abs_projection_a"], own["mean_abs_projection_b"]
        grew = mb / ma if ma > 0 else float("nan")
        if ov > max(0.30, fl * 3):
            call = f"geometry PRESERVED (overlap {ov:.2f}); magnitude x{grew:.2f}  -> favours H1"
        elif ov <= fl * 1.5:
            call = f"geometry MOVED (overlap {ov:.2f} at the noise floor {fl:.2f}) -> favours H2"
        else:
            call = f"ambiguous (overlap {ov:.2f}, floor {fl:.2f})"
        print(f"  {pair:<14} {call}")
    print("\nH1 = the direction pre-exists and post-training amplifies it (high overlap, rising")
    print("magnitude). H2 = post-training builds new geometry (low overlap / rotation).")
    print("Overlap alone cannot separate them, which is why magnitude is printed too (ADR 002).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
