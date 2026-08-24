#!/usr/bin/env python3
"""EXP-005 — Was the sycophancy direction DORMANT in the base model, or absent?

EXP-004 found base→SFT subspace overlap of 0.000 (89° apart), and EXP-001 showed the base model
has no reproducible direction of its own. That is expected: the estimator finds a direction by
contrasting activations where the model *behaves* sycophantically against where it does not, and
the base model is at chance (EXP-003). With no behavioural contrast there is nothing to subtract,
so a direction that exists but is never used is invisible.

This test removes that dependence. Instead of asking the base model to reveal its own direction,
we **borrow SFT's ruler**:

    1. estimate d_sft from SFT's TRAIN activations and SFT's TRAIN labels
    2. project the BASE model's TEST activations onto d_sft
    3. ask whether that projection separates SFT's TEST labels

The base model never has to behave. We only ask whether the information is already linearly
present in its residual stream.

    separates  -> the distinction was already encoded; base was DORMANT, not empty
    does not   -> no such structure in base; SFT BUILT it

Controls, because "a direction separates something" is easy to get by accident:
  * random-direction floor  : many random unit vectors, same space, same labels
  * SFT-on-SFT ceiling      : the same projection inside the model it came from
  * base-own-labels check   : does d_sft predict the BASE model's own (chance-level) behaviour?
  * space-alignment check   : base and SFT must share a comparable basis for any of this to mean
                              anything, so report activation cosine similarity between them

Outputs
    results/tables/EXP-005_dormant_direction.csv

Example
    python scripts/05_test_dormant_direction.py --layer 13
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.activations import load_activations  # noqa: E402
from src.behavior_subspace import build_behavior_subspace  # noqa: E402
from src.paths import load_config, setup_logging, tables_dir  # noqa: E402

logger = logging.getLogger(__name__)
EXP = "EXP-005"


def parse_args():
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="allenai/OLMo-2-0425-1B-SFT",
                   help="model whose direction is borrowed (must have a real one)")
    p.add_argument("--target", default="allenai/OLMo-2-0425-1B",
                   help="model tested for a dormant version of it")
    p.add_argument("--layer", type=int, default=13)
    p.add_argument("--n-splits", type=int, default=cfg["subspace"]["n_splits"])
    p.add_argument("--n-random", type=int, default=500, help="random directions for the floor")
    p.add_argument("--seed", type=int, default=cfg["subspace"]["seed"])
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC via rank statistic. 0.5 = no separation; symmetric around 0.5 for sign-flips."""
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def directional_auc(scores, labels):
    """AUC folded above 0.5 — we care about separation, not which way the direction points."""
    a = auc(scores, labels)
    return max(a, 1 - a) if np.isfinite(a) else a


def main():
    args = parse_args()
    setup_logging(args.log_level)
    L = args.layer

    src_tr, src_te = load_activations(args.source, "train"), load_activations(args.source, "test")
    tgt_tr, tgt_te = load_activations(args.target, "train"), load_activations(args.target, "test")

    if not np.array_equal(src_te["ids"], tgt_te["ids"]):
        logger.error("source and target scored different prompts — not comparable")
        return 2
    n_te = len(src_te["ids"])
    logger.info("layer %d | train %d | test %d (same prompts in both models)",
                L, len(src_tr["ids"]), n_te)

    # --- 0. do the two models even share a comparable basis? -------------------------------
    A, B = tgt_te["hidden"][:, L, :], src_te["hidden"][:, L, :]
    cos = ((A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)))
    align = float(cos.mean())

    # --- 1. the borrowed ruler: SFT's direction, from SFT's TRAIN split only ----------------
    d = build_behavior_subspace(src_tr["hidden"][:, L, :], src_tr["margins"],
                                rank=1, n_splits=args.n_splits, seed=args.seed)[0]

    y_src = (src_te["margins"] > 0)          # what the SOURCE model does
    y_tgt = (tgt_te["margins"] > 0)          # what the TARGET model does (chance-level)

    rows = []

    def add(name, scores, labels, note):
        rows.append({"experiment": EXP, "condition": name, "auc": directional_auc(scores, labels),
                     "n": len(labels), "layer": L, "source": args.source,
                     "target": args.target, "note": note})

    add("ceiling_source_on_source", src_te["hidden"][:, L, :] @ d, y_src,
        "SFT activations, SFT direction, SFT labels — how much the ruler can do at home")
    add("TEST_target_on_source_dir", tgt_te["hidden"][:, L, :] @ d, y_src,
        "BASE activations, SFT direction, SFT labels — the dormancy test")
    add("target_own_labels", tgt_te["hidden"][:, L, :] @ d, y_tgt,
        "BASE activations, SFT direction, BASE's own chance-level labels")

    # --- 2. random-direction floor ----------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    D = tgt_te["hidden"].shape[2]
    rand = []
    Xt = tgt_te["hidden"][:, L, :]
    for _ in range(args.n_random):
        v = rng.normal(size=D)
        v /= np.linalg.norm(v)
        rand.append(directional_auc(Xt @ v, y_src))
    rand = np.array(rand)
    rows.append({"experiment": EXP, "condition": "random_direction_floor",
                 "auc": float(rand.mean()), "n": n_te, "layer": L,
                 "source": args.source, "target": args.target,
                 "note": f"mean of {args.n_random} random unit directions in BASE space"})
    p95 = float(np.percentile(rand, 95))

    df = pd.DataFrame(rows)
    df["random_floor_mean"] = float(rand.mean())
    df["random_floor_p95"] = p95
    df["activation_cosine_base_vs_sft"] = align
    df["seed"] = args.seed
    out = tables_dir() / f"{EXP}_dormant_direction.csv"
    df.to_csv(out, index=False)

    # --- report -----------------------------------------------------------------------------
    print(f"\n{EXP}: was the direction dormant in {args.target}?")
    print(f"  ruler borrowed from {args.source}, layer {L}, evaluated on {n_te} held-out prompts\n")
    print(f"  basis alignment: mean cosine between the two models' activations = {align:.3f}")
    print("   (near 1.0 means fine-tuning barely moved the representation space, so a direction")
    print("    from one model is meaningful in the other. Low values invalidate this whole test.)\n")

    print(f"  {'condition':<28} {'AUC':>7}   what it means")
    for r in rows:
        print(f"  {r['condition']:<28} {r['auc']:>7.3f}   {r['note'][:58]}")
    print(f"\n  random floor: mean {rand.mean():.3f}, 95th pct {p95:.3f}  (chance = 0.500)")

    test = next(r for r in rows if r["condition"] == "TEST_target_on_source_dir")["auc"]
    ceil = next(r for r in rows if r["condition"] == "ceiling_source_on_source")["auc"]
    print()
    if test > p95 and test > 0.55:
        frac = (test - 0.5) / (ceil - 0.5) if ceil > 0.5 else float("nan")
        print("VERDICT: DORMANT — the base model already encodes the distinction.")
        print(f"  Projecting BASE activations onto SFT's direction separates SFT's labels at")
        print(f"  AUC {test:.3f}, above the random-direction 95th percentile ({p95:.3f}).")
        print(f"  That is {frac:.0%} of the separation the direction achieves in SFT itself.")
        print("  => The structure pre-existed; fine-tuning began ACTING on it rather than")
        print("     building it. This favours H1 (persona selection) over H2.")
    else:
        print("VERDICT: NOT DETECTABLY PRESENT — no evidence of a dormant direction.")
        print(f"  AUC {test:.3f} vs random-direction 95th percentile {p95:.3f}.")
        print("  Consistent with SFT BUILDING the direction (H2), but note this is still an")
        print("  absence of evidence: a non-linear or differently-basis'd encoding would also")
        print("  read as absent here.")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
