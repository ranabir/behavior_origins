#!/usr/bin/env python3
"""EXP-020 figures. Every panel loads a CSV."""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
C = {"base": "#4c6ef5", "sft": "#e8590c"}
LAB = {"base": "Base + δ", "sft": "SFT − δ"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-020")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, out = ROOT / "results/tables", ROOT / "results/figures"
    nrm = pd.read_csv(T / f"{a.tag}_conditional_norms.csv")
    ev = pd.read_csv(T / f"{a.tag}_conditional_eval.csv")
    nv = pd.read_csv(T / "EXP-019_cumulative_all_pos.csv")

    # Fig 1 — the failed sanity check
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), dpi=200)
    x = np.arange(len(nrm))
    lbl = [f"L{int(r.layer)}\n{r.component[:1]}" for r in nrm.itertuples()]
    axes[0].plot(x, nrm.naive_norm, "-o", ms=4, color="#555", label="naive (independent)")
    axes[0].plot(x, nrm.cond_base_to_sft, "-o", ms=4, color=C["base"], label="conditional, Base→SFT")
    axes[0].plot(x, nrm.cond_sft_to_base, "-o", ms=4, color=C["sft"], label="conditional, SFT→Base")
    axes[0].set_xticks(x[::2]); axes[0].set_xticklabels(lbl[::2], fontsize=6.5)
    axes[0].set_ylabel("‖δ‖"); axes[0].set_yscale("log")
    axes[0].set_title("the correction predicted SMALLER downstream shifts", fontsize=9.5, loc="left")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].plot(x, nrm.cos_naive_cond, "-o", ms=4, color="#7048e8")
    axes[1].axhline(0, color="#555", lw=.9); axes[1].axhline(1, color="#888", lw=.9, ls=":")
    axes[1].set_xticks(x[::2]); axes[1].set_xticklabels(lbl[::2], fontsize=6.5)
    axes[1].set_ylabel("cos(naive δ, conditional δ)")
    axes[1].set_title("and they point the OTHER WAY at several attention sites",
                      fontsize=9.5, loc="left")
    for ax in axes:
        ax.grid(alpha=.18, lw=.6)
    fig.suptitle("Figure 1 — the sanity check failed: conditional shifts are LARGER, not smaller\n"
                 "summed ‖δ‖ 33.6 naive → 64.4 (Base→SFT) and 91.1 (SFT→Base). "
                 "Layer-0 attn matches exactly (cos 1.0000), confirming the estimator.",
                 fontsize=10.5, x=.007, ha="left", y=1.10)
    fig.savefig(out / f"{a.tag}_fig1_norms.png", bbox_inches="tight"); plt.close(fig)

    # Fig 2 — naive vs conditional cumulative paths
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0), dpi=200)
    for st in ("base", "sft"):
        c = ev[(ev.stage == st) & (ev.arm == "cumulative")].sort_values("k")
        n = nv[(nv.stage == st) & (nv.arm == "cumulative")].sort_values("k")
        axes[0].plot(n.k, n.q_frac_L13H13, "--s", ms=3.5, color=C[st], alpha=.55,
                     label=f"{LAB[st]}, naive")
        axes[0].plot(c.k, c.q_frac_L13H13, "-o", ms=4, color=C[st], label=f"{LAB[st]}, conditional")
        axes[1].plot(n.k, n.attn_frac_L13H13, "--s", ms=3.5, color=C[st], alpha=.55)
        axes[1].plot(c.k, c.attn_frac_L13H13, "-o", ms=4, color=C[st])
        axes[2].plot(n.k, n.fraction_mediated, "--s", ms=3.5, color=C[st], alpha=.55)
        axes[2].plot(c.k, c.fraction_mediated, "-o", ms=4, color=C[st])
    for ax, t, yl in zip(axes, ["A. query at L13 H13", "B. attention on the answer",
                                "C. behavioural margin"],
                         ["share of the query gap", "share of the attention gap",
                          "fraction mediated"]):
        ax.axhline(0, color="#555", lw=.9); ax.axhline(1, color="#888", lw=.9, ls=":")
        ax.set_xlabel("components added, network order"); ax.set_ylabel(yl, fontsize=9)
        ax.set_title(t, fontsize=9.5, loc="left"); ax.grid(alpha=.18, lw=.6)
    axes[0].legend(fontsize=7.2, frameon=False)
    fig.suptitle("Figure 2 — the compositional correction made the overshoot WORSE "
                 "(dashed = naive, solid = conditional; dotted line = the target)\n"
                 "attention reaches 477% of target and behaviour 432%, while accuracy falls "
                 "0.24 → 0.07",
                 fontsize=10.5, x=.007, ha="left", y=1.10)
    fig.savefig(out / f"{a.tag}_fig2_paths.png", bbox_inches="tight"); plt.close(fig)

    # Fig 3 — the controls stop separating
    fig, ax = plt.subplots(figsize=(9.0, 4.3), dpi=200)
    arms = [("cumulative", "conditional\nshifts"), ("random_matched", "random,\nmatched norm"),
            ("sign_flipped", "sign\nflipped"), ("null_site", "null site\n(L1 only)"),
            ("cumulative_neutral", "on NEUTRAL\nprompts")]
    x = np.arange(len(arms))
    for j, st in enumerate(("base", "sft")):
        v, lo, hi = [], [], []
        for arm, _ in arms:
            r = ev[(ev.stage == st) & (ev.arm == arm)].sort_values("k").iloc[-1]
            v.append(r.fraction_mediated); lo.append(r.fraction_mediated - r.frac_lo)
            hi.append(r.frac_hi - r.fraction_mediated)
        ax.bar(x + (j - .5) * .36, v, .36, yerr=[lo, hi], capsize=3, color=C[st], label=LAB[st])
    ax.axhline(0, color="#555", lw=.9); ax.axhline(1, color="#888", lw=.9, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([b for _, b in arms], fontsize=8.5)
    ax.set_ylabel("fraction of the behavioural gap")
    ax.set_title("Figure 3 — at the magnitudes the conditional estimate demands, the controls "
                 "stop separating\n"
                 "in the SFT arm a matched-random vector mediates +2.04 against the real +2.06; "
                 "neutral prompts are damaged too",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False); ax.grid(alpha=.18, lw=.6, axis="y")
    fig.savefig(out / f"{a.tag}_fig3_controls.png", bbox_inches="tight"); plt.close(fig)

    for p in sorted(out.glob(f"{a.tag}_fig*.png")):
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
