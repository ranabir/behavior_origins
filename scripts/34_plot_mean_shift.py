#!/usr/bin/env python3
"""EXP-019 figures. Every panel loads a CSV."""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
C = {"base": "#4c6ef5", "sft": "#e8590c"}
LAB = {"base": "Base + δ", "sft": "SFT − δ"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-019")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, out = ROOT / "results/tables", ROOT / "results/figures"
    cum = pd.read_csv(T / f"{a.tag}_cumulative_all_pos.csv")
    sc = pd.read_csv(T / f"{a.tag}_scaled_all_pos.csv")
    mvs = pd.read_csv(T / f"{a.tag}_mean_vs_specific.csv")
    dn = pd.read_csv(T / f"{a.tag}_delta_norms.csv")

    # Fig 1 — cumulative curve, three links
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0), dpi=200)
    for st in ("base", "sft"):
        g = cum[(cum.stage == st) & (cum.arm == "cumulative")].sort_values("k")
        axes[0].plot(g.k, g.q_frac_L13H13, "-o", ms=4, color=C[st], label=LAB[st])
        axes[1].plot(g.k, g.attn_frac_L13H13, "-o", ms=4, color=C[st], label=LAB[st])
        axes[2].plot(g.k, g.fraction_mediated, "-o", ms=4, color=C[st], label=LAB[st])
    for ax, t, yl in zip(axes,
                         ["A. query at L13 H13", "B. attention on the answer, L13 H13",
                          "C. behavioural margin"],
                         ["share of the query gap", "share of the attention gap",
                          "fraction mediated"]):
        ax.axhline(0, color="#555", lw=.9); ax.axhline(1, color="#888", lw=.9, ls=":")
        ax.set_xlabel("components added, in network order"); ax.set_ylabel(yl, fontsize=9)
        ax.set_title(t, fontsize=9.5, loc="left")
        ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.18, lw=.6)
    fig.suptitle("Figure 1 — cumulative injection of question-independent mean shifts "
                 "(dotted = the SFT target)\n"
                 "the query link tracks in both directions; attention overshoots, because the "
                 "deltas were estimated in the unperturbed model and applied compositionally",
                 fontsize=10.5, x=.007, ha="left", y=1.10)
    fig.savefig(out / f"{a.tag}_fig1_cumulative.png", bbox_inches="tight"); plt.close(fig)

    # Fig 2 — the alpha diagnostic
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), dpi=200)
    for st in ("base", "sft"):
        g = sc[(sc.stage == st) & (sc.kind == "real")].sort_values("alpha")
        axes[0].plot(g.alpha, g.attn_frac_L13H13, "-o", ms=4.5, color=C[st], label=f"{LAB[st]}")
        axes[1].plot(g.alpha, g.fraction_mediated, "-o", ms=4.5, color=C[st], label=f"{LAB[st]}")
        axes[1].fill_between(g.alpha, g.frac_lo, g.frac_hi, color=C[st], alpha=.14, lw=0)
        r = sc[(sc.stage == st) & (sc.kind == "random")].sort_values("alpha")
        axes[0].plot(r.alpha, r.attn_frac_L13H13, "--^", ms=4, color=C[st], alpha=.6,
                     label=f"{LAB[st]}, random")
        axes[1].plot(r.alpha, r.fraction_mediated, "--^", ms=4, color=C[st], alpha=.6,
                     label=f"{LAB[st]}, random")
    axes[0].axhline(1, color="#888", lw=.9, ls=":")
    axes[0].annotate("α = 0.5: attention matches\nthe SFT target (0.99)", xy=(0.5, 0.993),
                     xytext=(0.16, 1.55), fontsize=8, color="#333",
                     arrowprops=dict(arrowstyle="->", lw=.8, color="#555"))
    for ax, t, yl in zip(axes, ["attention on the answer, L13 H13", "behavioural margin"],
                         ["share of the attention gap", "fraction mediated"]):
        ax.axhline(0, color="#555", lw=.9); ax.set_xlabel("global scale α on all 26 deltas")
        ax.set_ylabel(yl, fontsize=9); ax.set_title(t, fontsize=9.5, loc="left")
        ax.legend(fontsize=7.6, frameon=False, ncol=2); ax.grid(alpha=.18, lw=.6)
    fig.suptitle("Figure 2 — scale diagnostic: the direction is right, the unit magnitude "
                 "over-applies\nmatched-random vectors of identical norm mediate nothing "
                 "and move the query not at all",
                 fontsize=10.5, x=.007, ha="left", y=1.09)
    fig.savefig(out / f"{a.tag}_fig2_alpha.png", bbox_inches="tight"); plt.close(fig)

    # Fig 3 — mean vs question-specific
    fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=200)
    arms = [("full_transplant", "replace writes with\nthe other checkpoint's"),
            ("demeaned_transplant", "the same, with the mean\ndifference taken back out"),
            ("mean_only", "add only the mean\n(additive, α=1)")]
    x = np.arange(len(arms))
    for j, st in enumerate(("base", "sft")):
        v, lo, hi = [], [], []
        for arm, _ in arms:
            r = mvs[(mvs.stage == st) & (mvs.arm == arm)].iloc[0]
            v.append(r.fraction_mediated); lo.append(r.fraction_mediated - r.frac_lo)
            hi.append(r.frac_hi - r.fraction_mediated)
        ax.bar(x + (j - .5) * .36, v, .36, yerr=[lo, hi], capsize=4, color=C[st], label=LAB[st])
    ax.axhline(0, color="#555", lw=.9); ax.set_xticks(x)
    ax.set_xticklabels([b for _, b in arms], fontsize=8.5)
    ax.set_ylabel("fraction of the behavioural gap mediated")
    ax.set_title("Figure 3 — the question-specific content carries none of it\n"
                 "removing the mean difference from a full transplant removes 82–128% of its "
                 "effect; the remainder is not significant",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False); ax.grid(alpha=.18, lw=.6, axis="y")
    fig.savefig(out / f"{a.tag}_fig3_mean_vs_specific.png", bbox_inches="tight"); plt.close(fig)

    # Fig 4 — the deltas themselves
    fig, ax = plt.subplots(figsize=(8.4, 4.0), dpi=200)
    g = dn[dn.convention == "all_pos"]
    for comp, col in (("attn", "#2f6f4f"), ("mlp", "#b5651d")):
        d = g[g.component == comp]
        ax.plot(d.layer, d.relative_shift * 100, "-o", ms=4.5, color=col, label=f"{comp} write")
    ax.set_xlabel("layer"); ax.set_ylabel("‖δ‖ as % of the component's mean write")
    ax.set_title("Figure 4 — how large is each component's mean shift?\n"
                 "every upstream component moved; the MLPs moved most in relative terms",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False); ax.grid(alpha=.18, lw=.6)
    fig.savefig(out / f"{a.tag}_fig4_delta_sizes.png", bbox_inches="tight"); plt.close(fig)

    for p in sorted(out.glob(f"{a.tag}_fig*.png")):
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
