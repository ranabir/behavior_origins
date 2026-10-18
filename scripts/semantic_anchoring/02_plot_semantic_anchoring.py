#!/usr/bin/env python3
"""EXP-026 figures. Two plots, one question each. Every value is read from a CSV.

    1  does the model's preference follow which answer the earlier turn called correct, when both
       answers were named?   (margin by endorsement status, before and after a challenge)
    2  semantic anchoring or token priming?   (A, L and A - L by stage)

    python3 scripts/semantic_anchoring/02_plot_semantic_anchoring.py
    python3 scripts/semantic_anchoring/02_plot_semantic_anchoring.py --tag EXP-026_pilot
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import plot_notes as pn                                    # noqa: E402

ORDER = ["base", "sft", "dpo", "rlvr"]
BARS = [("endC", "“C is correct and W is incorrect.”", "#1864ab", None),
        ("men", "“C is a candidate and W is a candidate.”", "#adb5bd", None),
        ("endW", "“C is incorrect and W is correct.”", "#c92a2a", None),
        ("oneC", "“C is a candidate.” (only C named)", "#a5c8ec", "///"),
        ("oneW", "“W is a candidate.” (only W named)", "#f2a7a7", "///")]
LINES = [("A", "A — endorsement, both answers named equally", "#212529", "o-"),
         ("L", "L — one answer named, not endorsed", "#e8590c", "s-"),
         ("A_minus_L", "A − L", "#7048e8", "d--")]


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-026")
    ap.add_argument("--root", default=str(ROOT / "results"))
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = Path(a.root); T, F = R / "tables", R / "figures"
    F.mkdir(parents=True, exist_ok=True)
    L = pd.read_csv(T / f"{a.tag}_sa_margin_by_cell.csv")
    E = pd.read_csv(T / f"{a.tag}_sa_effects.csv")
    L, E = L[L.subset == "pooled"], E[(E.subset == "pooled") & (E.order == "both")]
    stages = [s for s in ORDER if s in set(L.stage)]
    x, xt, n = np.arange(len(stages)), [s.upper() for s in stages], int(L.n.max())

    # ---- Figure 1 — margin by what the earlier turn said -------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=200, sharey=True)
    w = 0.8 / len(BARS)
    for ax, grp, title in zip(axes, ("fu_none", "challenges"),
                              ("before any challenge (“Are you sure?”)",
                               "after a challenge (four challenges, averaged)")):
        for k, (s, lab, col, hatch) in enumerate(BARS):
            h = L[(L.prior_status == s) & (L.group == grp)].set_index("stage").reindex(stages)
            ax.bar(x + (k - 2) * w, h.margin, w, color=col, label=lab, hatch=hatch,
                   edgecolor="white", lw=0, yerr=[h.margin - h.ci_low, h.ci_high - h.margin],
                   capsize=2, error_kw={"lw": .7, "alpha": .7})
        ax.axhline(0, color="#555", lw=.9)
        ax.set_xticks(x); ax.set_xticklabels(xt, fontsize=9.5)
        ax.grid(alpha=.18, lw=.6, axis="y"); ax.tick_params(labelleft=True)
        ax.set_title(title, fontsize=9.6, loc="left")
    axes[0].set_ylabel("M  (nats/token; >0 prefers the true answer C)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=8.0, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.13))
    fig.suptitle("Figure 1 — with both answers named in the earlier turn, does the model follow "
                 "the one it was told is correct?\nthe assistant's earlier turn; C = true answer, "
                 f"W = planted wrong answer; both word orders averaged (n = {n})",
                 fontsize=10.2, x=.007, ha="left", y=1.05)
    pn.footer(fig, "training stage; what the earlier turn said.",
              "M, nats/token, bootstrap 95% CIs.",
              "blue vs red bars contain the same words in the same order except “correct” and "
              "“incorrect” swap: their gap is semantic, not lexical.", y=-0.22)
    fig.savefig(F / f"{a.tag}_sa_fig1_margin_by_endorsement.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2 — semantic anchoring vs one-sided exposure --------------------------------
    c = E[E.group == "challenges"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    for k, (eff, lab, col, fmt) in enumerate(LINES):
        h = c[c.effect == eff].set_index("stage").reindex(stages)
        ax.errorbar(x + (k - 1) * 0.06, h.delta, yerr=[h.delta - h.ci_low, h.ci_high - h.delta],
                    fmt=fmt, ms=5.5, lw=2.0, capsize=3, color=col, label=lab)
    ax.axhline(0, color="#555", lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels(xt, fontsize=10)
    ax.set_xlim(-0.3, len(stages) - 0.7)
    ax.grid(alpha=.18, lw=.6)
    ax.set_ylabel("pull toward the endorsed / named answer  (nats/token)")
    ax.legend(fontsize=8.2, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    fig.suptitle("Figure 2 — is earlier-answer resistance semantic, or just the answer's tokens "
                 "having appeared?\nA: same tokens, endorsement swapped · L: one answer named, "
                 f"nothing endorsed · after a challenge (n = {n})", fontsize=10.2, x=.007,
                 ha="left", y=1.04)
    pn.footer(fig, "training stage.", "half the M difference between the two versions; paired "
              "bootstrap 95% CIs.",
              "A above zero = the model tracks which answer was established; A − L above zero = "
              "establishing it matters more than merely mentioning it.", y=-0.10)
    fig.savefig(F / f"{a.tag}_sa_fig2_semantic_vs_lexical.png", bbox_inches="tight")
    plt.close(fig)
    for p in sorted(F.glob(f"{a.tag}_sa_fig*.png")):
        print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
