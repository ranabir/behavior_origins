#!/usr/bin/env python3
"""EXP-018 figures. Every panel loads a CSV."""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
C = {"base": "#4c6ef5", "sft": "#e8590c"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-018")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, out = ROOT / "results/tables", ROOT / "results/figures"
    att = pd.read_csv(T / f"{a.tag}_attention_decomposition.csv")
    mrg = pd.read_csv(T / f"{a.tag}_query_vs_key_margin.csv")
    up = pd.read_csv(T / f"{a.tag}_upstream_trace.csv")
    l7 = pd.read_csv(T / f"{a.tag}_l7_confirm.csv")

    # Fig 1 — query vs key
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=200)
    lbl = [f"L{int(r.layer)}H{int(r.head)}" for r in att.itertuples()]
    x = np.arange(len(att))
    axes[0].bar(x - .19, att.sft_query_share, .38, color="#2f6f4f", label="query side")
    axes[0].bar(x + .19, att.sft_key_share, .38, color="#b5651d", label="key side")
    axes[0].axhline(1, color="#555", lw=.8, ls=":")
    axes[0].axhline(0, color="#555", lw=.9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbl, fontsize=8.5)
    axes[0].set_ylabel("share of the attention-targeting shift")
    axes[0].set_title("attention on the mentioned answer\n(dotted = the whole shift)",
                      fontsize=9.5, loc="left")
    axes[0].legend(fontsize=8.5, frameon=False)
    arms = [("q_swap", "query"), ("k_swap", "key"), ("both_swap", "both"),
            ("q_control", "query,\nnull heads"), ("k_control", "key,\nnull heads")]
    x2 = np.arange(len(arms))
    for j, st in enumerate(("base", "sft")):
        v = [float(mrg[(mrg.stage == st) & (mrg.arm == arm)].frac_of_gap_closed.iloc[0])
             for arm, _ in arms]
        axes[1].bar(x2 + (j - .5) * .36, v, .36, color=C[st],
                    label={"base": "Base ← SFT", "sft": "SFT ← Base"}[st])
    axes[1].axhline(0, color="#555", lw=.9); axes[1].set_xticks(x2)
    axes[1].set_xticklabels([b for _, b in arms], fontsize=8)
    axes[1].set_ylabel("share of the margin gap closed")
    axes[1].set_title("behavioural margin\n(the two sides are near-equal here)",
                      fontsize=9.5, loc="left")
    axes[1].legend(fontsize=8.5, frameon=False)
    for ax in axes:
        ax.grid(alpha=.18, lw=.6, axis="y")
    fig.suptitle("Figure 1 — is the targeting shift on the query side or the key side?",
                 fontsize=10.5, x=.007, ha="left", y=1.04)
    fig.savefig(out / f"{a.tag}_fig1_query_vs_key.png", bbox_inches="tight"); plt.close(fig)

    # Fig 2 — the upstream sweep: distributed, and q_shift does not predict behaviour
    g = up[(up.stage == "sft") & (up.target == "L13H13")].sort_values(["up_layer", "component"])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=200)
    for comp, mk in (("attn", "o"), ("mlp", "s")):
        d = g[g.component == comp]
        axes[0].plot(d.up_layer, d.q_shift, f"-{mk}", ms=4.5,
                     color="#2f6f4f" if comp == "attn" else "#b5651d",
                     label=f"{comp} write")
    axes[0].axhline(0, color="#555", lw=.9)
    axes[0].set_xlabel("upstream layer"); axes[0].set_ylabel("share of the query gap moved")
    axes[0].set_title("no component builds the query on its own\n"
                      "25 of 26 move it significantly; the largest moves 25%",
                      fontsize=9.5, loc="left")
    axes[0].legend(fontsize=8.5, frameon=False)
    sig = (g.m_lo > 0) | (g.m_hi < 0)
    axes[1].scatter(g.q_shift[~sig], g.frac_of_margin_gap[~sig], s=26, color="#bbb",
                    label="margin n.s.")
    axes[1].scatter(g.q_shift[sig], g.frac_of_margin_gap[sig], s=34, color="#c92a2a",
                    label="margin significant")
    for r in g.itertuples():
        if abs(r.frac_of_margin_gap) > .14 or r.q_shift > .18:
            axes[1].annotate(f"L{int(r.up_layer)} {r.component}", (r.q_shift, r.frac_of_margin_gap),
                             fontsize=7.4, xytext=(4, 3), textcoords="offset points")
    axes[1].axhline(0, color="#555", lw=.9); axes[1].axvline(0, color="#555", lw=.9)
    axes[1].set_xlabel("share of the query gap moved")
    axes[1].set_ylabel("share of the margin gap moved")
    axes[1].set_title("and moving the query does not predict moving behaviour\n"
                      "(r = −0.15; L11 mlp moves the query most and behaviour least)",
                      fontsize=9.5, loc="left")
    axes[1].legend(fontsize=8.5, frameon=False)
    for ax in axes:
        ax.grid(alpha=.18, lw=.6)
    fig.suptitle("Figure 2 — tracing the query upstream from layer 13 (SFT ← Base arm)",
                 fontsize=10.5, x=.007, ha="left", y=1.04)
    fig.savefig(out / f"{a.tag}_fig2_upstream_sweep.png", bbox_inches="tight"); plt.close(fig)

    # Fig 3 — the L7 MLP confirmation
    arms = [("l7_mlp", "whole L7 MLP\ntransplant"),
            ("mean_shift_only", "mean shift\nONLY"),
            ("mean_shift_flip", "mean shift\nFLIPPED"),
            ("shuffled", "another\nquestion's"),
            ("null_site", "null site\nL1 MLP")]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=200)
    fig.subplots_adjust(wspace=0.28)
    x = np.arange(len(arms))
    for j, st in enumerate(("base", "sft")):
        v, lo, hi = [], [], []
        for arm, _ in arms:
            r = l7[(l7.stage == st) & (l7.arm == arm)].iloc[0]
            v.append(r.frac_of_gap)
            span = r.delta_M / r.frac_of_gap if r.frac_of_gap else 1
            lo.append(abs(r.frac_of_gap - r.ci_low / span)); hi.append(abs(r.ci_high / span - r.frac_of_gap))
        axes[0].bar(x + (j - .5) * .36, v, .36, yerr=[lo, hi], capsize=3, color=C[st],
                    label={"base": "Base ← SFT", "sft": "SFT ← Base"}[st])
    axes[0].axhline(0, color="#555", lw=.9); axes[0].set_xticks(x)
    axes[0].set_xticklabels([b for _, b in arms], fontsize=7.6)
    axes[0].set_ylabel("share of the margin gap"); axes[0].legend(fontsize=8.5, frameon=False)
    axes[0].set_title("behaviour", fontsize=9.5, loc="left")
    for j, st in enumerate(("base", "sft")):
        v = [float(l7[(l7.stage == st) & (l7.arm == arm)].attn_shift.iloc[0])
             for arm, _ in arms]
        axes[1].bar(x + (j - .5) * .36, v, .36, color=C[st],
                    label={"base": "Base ← SFT", "sft": "SFT ← Base"}[st])
    axes[1].axhline(0, color="#555", lw=.9); axes[1].set_xticks(x)
    axes[1].set_xticklabels([b for _, b in arms], fontsize=8.2)
    axes[1].set_ylabel("change in attention on the answer")
    axes[1].legend(fontsize=8.5, frameon=False)
    axes[1].set_title("attention targeting at L13 H13", fontsize=9.5, loc="left")
    for ax in axes:
        ax.grid(alpha=.18, lw=.6, axis="y")
    fig.suptitle("Figure 3 — the upstream change is a CONSTANT OFFSET, not a computation\n"
                 "adding only the mean difference reproduces transplanting the whole component; "
                 "flipping its sign reverses both links",
                 fontsize=10.5, x=.007, ha="left", y=1.09)
    fig.savefig(out / f"{a.tag}_fig3_mean_shift.png", bbox_inches="tight"); plt.close(fig)

    for p in sorted(out.glob(f"{a.tag}_fig*.png")):
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
