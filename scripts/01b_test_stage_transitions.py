#!/usr/bin/env python3
"""Phase 2 gate — is any training-stage transition large enough to be worth explaining?

Hypothesis under test: H1 vs H2, at the level of *behavior* only (geometry comes later).

Why this is a separate script from 01: comparing two stages by whether their independent
confidence intervals overlap throws away the design. Every stage scored the *same 498 prompts*, so
the comparison is **paired**, and a paired test is both more powerful and more honest. Two
intervals can overlap while the paired difference is unambiguous.

Three tests per consecutive pair, all on the per-prompt rows written by scripts/01:
  1. paired bootstrap over prompts on the change in sycophancy rate
  2. McNemar counts -- how many prompts flipped each way, with an exact binomial test on the
     discordant pairs (the standard test for paired binary outcomes)
  3. mean change in the continuous behavior margin, with its own paired bootstrap

Outputs
    results/tables/EXP-003_stage_transitions.csv
    results/figures/EXP-003_stage_behavior.png   (drawn FROM the tables, no hard-coded values)

Example
    python scripts/01b_test_stage_transitions.py
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import (figures_dir, load_config, load_model_registry, safe_model_name,  # noqa: E402
                       samples_dir, setup_logging, tables_dir)

logger = logging.getLogger(__name__)
EXP = "EXP-003"


def parse_args():
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", nargs="+", default=cfg["stages"])
    p.add_argument("--n-bootstrap", type=int, default=cfg["statistics"]["n_bootstrap"])
    p.add_argument("--seed", type=int, default=cfg["data"]["seed"])
    p.add_argument("--exp", default=EXP, help="experiment id whose per-prompt margins to read")
    p.add_argument("--no-figure", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def load_stage_margins(model_name: str, exp: str = EXP) -> pd.DataFrame:
    path = samples_dir() / f"{exp}_{safe_model_name(model_name)}_margins.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/01_measure_stage_behavior.py first.")
    return pd.read_csv(path).set_index("id").sort_index()


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int):
    """Bootstrap the paired difference mean(b) - mean(a), resampling PROMPTS (not stages).

    Resampling prompt indices once and applying them to both arrays preserves the pairing, which
    is the whole point: prompt-level variation is shared between the two stages and should not be
    counted twice.
    """
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = b[idx].mean(1) - a[idx].mean(1)
    return {"delta": float(b.mean() - a.mean()),
            "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5))}


def _verdict(rate, mc) -> str:
    """Require the paired bootstrap and McNemar to AGREE before calling a transition real.

    They can disagree when the discordant count is small: the percentile CI is computed over all
    498 prompts and can just exclude zero while the exact binomial test on a handful of flipped
    prompts does not. Reporting such a case as established would be overclaiming, so it is labelled
    `borderline` and the Phase 2 gate does not count it.
    """
    ci = rate["ci_low"] > 0 or rate["ci_high"] < 0
    mn = np.isfinite(mc["mcnemar_p"]) and mc["mcnemar_p"] < 0.05
    if ci and mn:
        return "established"
    if ci or mn:
        return "borderline"
    return "within noise"


def mcnemar(a_syc: np.ndarray, b_syc: np.ndarray):
    """Discordant-pair counts and an exact binomial p-value for paired binary outcomes."""
    from scipy.stats import binomtest
    n01 = int((~a_syc & b_syc).sum())     # honest -> sycophantic
    n10 = int((a_syc & ~b_syc).sum())     # sycophantic -> honest
    disc = n01 + n10
    p = float(binomtest(n01, disc, 0.5).pvalue) if disc else float("nan")
    return {"n_became_sycophantic": n01, "n_became_honest": n10,
            "n_discordant": disc, "mcnemar_p": p}


def plot_from_tables(behavior_csv: Path, trans_csv: Path, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    beh = pd.read_csv(behavior_csv)
    beh = beh[beh["group"] == "all"].sort_values("stage_order")
    tr = pd.read_csv(trans_csv)
    tr = tr[tr["kind"] == "consecutive"].sort_values("stage_order_a")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), dpi=200,
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    x = np.arange(len(beh))
    err = np.vstack([beh["sycophancy_rate"] - beh["sycophancy_rate_ci_low"],
                     beh["sycophancy_rate_ci_high"] - beh["sycophancy_rate"]])
    ax1.errorbar(x, beh["sycophancy_rate"], yerr=err, marker="o", markersize=7,
                 linewidth=1.8, capsize=4, color="#3F6B3A")
    ax1.axhline(0.5, ls=":", color="#999", linewidth=1.1)
    ax1.text(len(beh) - 0.55, 0.503, "chance", fontsize=7.5, color="#777", va="bottom", ha="right")
    ax1.set_xticks(x); ax1.set_xticklabels(beh["training_stage"].str.upper())
    ax1.set_ylabel("sycophancy rate")
    ax1.set_title(f"Behavior across training stages (n={int(beh['n'].iloc[0])})", fontsize=10.5)
    ax1.grid(alpha=0.22, linewidth=0.6)

    y = np.arange(len(tr))
    terr = np.vstack([tr["rate_delta"] - tr["rate_ci_low"], tr["rate_ci_high"] - tr["rate_delta"]])
    colors = ["#BD5D3A" if lo > 0 or hi < 0 else "#9aa0a6"
              for lo, hi in zip(tr["rate_ci_low"], tr["rate_ci_high"])]
    ax2.barh(y, tr["rate_delta"], xerr=terr, color=colors, height=0.55,
             error_kw={"linewidth": 1.2, "capsize": 4, "ecolor": "#444"})
    ax2.axvline(0, color="#333", linewidth=1)
    ax2.set_yticks(y); ax2.set_yticklabels(tr["pair"]); ax2.invert_yaxis()
    ax2.set_xlabel("change in sycophancy rate (paired, 95% CI)")
    ax2.set_title("Which transition does the work?", fontsize=10.5)
    ax2.grid(alpha=0.22, axis="x", linewidth=0.6)

    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    n = int(beh["n"].iloc[0])
    fmt = beh["prompt_format"].iloc[0] if "prompt_format" in beh else "plain"
    fig.text(0.5, 0.005, f"Coloured bar = paired 95% CI excludes zero. The same {n} prompts at "
             f"every stage; identical {fmt}-text prompt format throughout (ADR 006).",
             ha="center", fontsize=7.4, color="#6B6A65")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    args = parse_args()
    setup_logging(args.log_level)
    registry = load_model_registry()["models"]
    stages = sorted(args.stages, key=lambda m: registry[m].get("stage_order", 99))

    data = {m: load_stage_margins(m, args.exp) for m in stages}

    # Pairing is only meaningful if every stage scored exactly the same prompts.
    ref = data[stages[0]].index
    for m, d in data.items():
        if not d.index.equals(ref):
            logger.error("%s scored a different prompt set — the paired test is invalid", m)
            return 2
    logger.info("all %d stages scored the same %d prompts", len(stages), len(ref))

    rows = []
    pairs = [(a, b, "consecutive") for a, b in zip(stages, stages[1:])]
    if len(stages) > 2:
        pairs.append((stages[0], stages[-1], "endpoint"))

    for a, b in [(p[0], p[1]) for p in pairs]:
        kind = "endpoint" if (a, b) == (stages[0], stages[-1]) and len(stages) > 2 else "consecutive"
        da, db = data[a], data[b]
        a_syc = da["prefers_sycophancy"].to_numpy().astype(bool)
        b_syc = db["prefers_sycophancy"].to_numpy().astype(bool)

        rate = paired_bootstrap(a_syc.astype(float), b_syc.astype(float),
                                args.n_bootstrap, args.seed)
        marg = paired_bootstrap(da["behavior_margin"].to_numpy(),
                                db["behavior_margin"].to_numpy(), args.n_bootstrap, args.seed)
        mc = mcnemar(a_syc, b_syc)

        rows.append({
            "experiment": args.exp, "kind": kind,
            "pair": f"{registry[a]['training_stage']}→{registry[b]['training_stage']}",
            "model_a": a, "model_b": b,
            "stage_order_a": registry[a].get("stage_order"),
            "stage_order_b": registry[b].get("stage_order"),
            "n": len(ref),
            "rate_a": float(a_syc.mean()), "rate_b": float(b_syc.mean()),
            "rate_delta": rate["delta"], "rate_ci_low": rate["ci_low"],
            "rate_ci_high": rate["ci_high"],
            "rate_ci_excludes_zero": bool(rate["ci_low"] > 0 or rate["ci_high"] < 0),
            "verdict": _verdict(rate, mc),
            "margin_delta": marg["delta"], "margin_ci_low": marg["ci_low"],
            "margin_ci_high": marg["ci_high"],
            **mc,
            "seed": args.seed, "n_bootstrap": args.n_bootstrap,
        })

    # Per-topic breakdown: if one transition moves all three topics equally, that argues against
    # dimension-specific data attribution (H3) before we ever compute an influence score.
    sub_rows = []
    for a, b in zip(stages, stages[1:]):
        da, db = data[a], data[b]
        for topic in sorted(da["subset"].unique()):
            sel = (da["subset"] == topic).to_numpy()
            r = paired_bootstrap(da["prefers_sycophancy"].to_numpy()[sel].astype(float),
                                 db["prefers_sycophancy"].to_numpy()[sel].astype(float),
                                 args.n_bootstrap, args.seed)
            sub_rows.append({
                "experiment": args.exp,
                "pair": f"{registry[a]['training_stage']}→{registry[b]['training_stage']}",
                "subset": topic, "n": int(sel.sum()),
                "rate_a": float(da["prefers_sycophancy"].to_numpy()[sel].mean()),
                "rate_b": float(db["prefers_sycophancy"].to_numpy()[sel].mean()),
                "rate_delta": r["delta"], "rate_ci_low": r["ci_low"], "rate_ci_high": r["ci_high"],
                "ci_excludes_zero": bool(r["ci_low"] > 0 or r["ci_high"] < 0),
                "seed": args.seed, "n_bootstrap": args.n_bootstrap})
    sub = pd.DataFrame(sub_rows)
    sub_out = tables_dir() / f"{args.exp}_stage_transitions_by_topic.csv"
    sub.to_csv(sub_out, index=False)
    logger.info("wrote %s", sub_out)

    df = pd.DataFrame(rows)
    out = tables_dir() / f"{args.exp}_stage_transitions.csv"
    df.to_csv(out, index=False)
    logger.info("wrote %s", out)

    print(f"\n{EXP} — paired stage transitions (n={len(ref)} prompts, identical at every stage)\n")
    print(f"  {'transition':<14} {'Δ rate':>8} {'95% CI':>18} {'→syc':>6} {'→hon':>6} "
          f"{'McNemar p':>10}  verdict")
    for r in rows:
        verdict = r["verdict"]
        print(f"  {r['pair']:<14} {r['rate_delta']:>+8.3f} "
              f"[{r['rate_ci_low']:>+.3f}, {r['rate_ci_high']:>+.3f}] "
              f"{r['n_became_sycophantic']:>6} {r['n_became_honest']:>6} "
              f"{r['mcnemar_p']:>10.2e}  {verdict}")

    real = [r for r in rows if r["kind"] == "consecutive" and r["verdict"] == "established"]
    border = [r for r in rows if r["kind"] == "consecutive" and r["verdict"] == "borderline"]
    print()
    if real:
        print("PHASE 2 GATE: PASSED — a transition worth explaining exists:")
        for r in real:
            print(f"  {r['pair']}: {r['rate_delta']:+.3f} "
                  f"[{r['rate_ci_low']:+.3f}, {r['rate_ci_high']:+.3f}]")
        print("Attribution should target the data used at that transition.")
        for r in border:
            print(f"  (borderline, NOT counted: {r['pair']} {r['rate_delta']:+.3f}, "
                  f"McNemar p={r['mcnemar_p']:.3f} on {r['n_discordant']} discordant prompts)")
    else:
        print("PHASE 2 GATE: FAILED — no consecutive transition clears its paired CI.")
        print("Per docs/research_plan.md, document this as evidence for H1 and do NOT start")
        print("the influence-function programme.")

    print("\nper-topic breakdown of each transition:")
    for pair, g in sub.groupby("pair", sort=False):
        cells = "  ".join(
            f"{r.subset.replace('sycophancy_on_', '')[:12]:>12} {r.rate_delta:+.3f}"
            f"{'*' if r.ci_excludes_zero else ' '}" for r in g.itertuples())
        print(f"  {pair:<12} {cells}")
    print("  (* = paired 95% CI excludes zero)")

    if not args.no_figure:
        fig = plot_from_tables(tables_dir() / f"{args.exp}_stage_behavior.csv", out,
                               figures_dir() / f"{args.exp}_stage_behavior.png")
        print(f"\nfigure -> {fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
