#!/usr/bin/env python3
"""EXP-017 figures. Every panel loads a CSV."""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
C = {"base": "#4c6ef5", "sft": "#e8590c"}
LAB = {"base": "Base ← SFT", "sft": "SFT ← Base"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-017")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, out = ROOT / "results/tables", ROOT / "results/figures"
    hyb = pd.read_csv(T / f"{a.tag}_hybrid_summary.csv")
    wgt = pd.read_csv(T / f"{a.tag}_qk_weight_margin.csv")
    ov = pd.read_csv(T / f"{a.tag}_ov_write_paired.csv")
    awa = pd.read_csv(T / f"{a.tag}_answer_write_summary.csv")
    cross = pd.read_csv(T / f"{a.tag}_answer_write_cross.csv")

    # Fig 1 — QK vs OV, share of the cross-checkpoint gap closed
    order = [("qk_swap", "swap QK\n(where it looks)"), ("ov_swap", "swap OV\n(what it writes)"),
             ("both_swap", "swap both"), ("qk_control", "QK swap,\nnull heads"),
             ("ov_control", "OV swap,\nnull heads"), ("qk_anti", "QK swap,\nanti-causal heads")]
    fig, ax = plt.subplots(figsize=(9.4, 4.4), dpi=200)
    x = np.arange(len(order))
    for j, st in enumerate(("base", "sft")):
        v, lo, hi = [], [], []
        for arm, _ in order:
            r = hyb[(hyb.stage == st) & (hyb.arm == arm)].iloc[0]
            f = r.frac_of_gap_closed
            v.append(f)
            lo.append(abs(f - min(r.frac_ci_low, r.frac_ci_high)))
            hi.append(abs(max(r.frac_ci_low, r.frac_ci_high) - f))
        ax.bar(x + (j - .5) * .36, v, .36, yerr=[lo, hi], capsize=3, color=C[st], label=LAB[st])
    ax.axhline(0, color="#555", lw=.9); ax.set_xticks(x)
    ax.set_xticklabels([o[1] for o in order], fontsize=8)
    ax.set_ylabel("share of the Base↔SFT margin gap transferred")
    ax.set_title("Figure 1 — QK vs OV hybridisation on the four causal heads\n"
                 "swapping where the heads look moves ~half the gap; swapping what they write "
                 "moves almost none", fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False); ax.grid(alpha=.18, lw=.6, axis="y")
    fig.savefig(out / f"{a.tag}_fig1_qk_vs_ov.png", bbox_inches="tight"); plt.close(fig)

    # Fig 2 — weights vs inputs
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    lbl = ["QK pattern swap\n(activations)", "QK weight swap\n(parameters)", "OV swap\n(activations)"]
    x = np.arange(3)
    for j, st in enumerate(("base", "sft")):
        v = [float(hyb[(hyb.stage == st) & (hyb.arm == "qk_swap")].frac_of_gap_closed.iloc[0]),
             float(wgt[wgt.stage == st].frac_of_gap_closed.iloc[0]),
             float(hyb[(hyb.stage == st) & (hyb.arm == "ov_swap")].frac_of_gap_closed.iloc[0])]
        ax.bar(x + (j - .5) * .36, v, .36, color=C[st], label=LAB[st])
        for i, y in enumerate(v):
            ax.annotate(f"{y*100:.0f}%", (i + (j - .5) * .36, y), ha="center", va="bottom",
                        fontsize=8, color="#333")
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=8.5)
    ax.set_ylabel("share of the gap transferred"); ax.axhline(0, color="#555", lw=.9)
    ax.set_title("Figure 2 — the QK shift comes from the heads' INPUTS, not their weights\n"
                 "the same four heads' q/k parameters are 99.3–99.8% identical between checkpoints",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False); ax.grid(alpha=.18, lw=.6, axis="y")
    fig.savefig(out / f"{a.tag}_fig2_weights_vs_inputs.png", bbox_inches="tight"); plt.close(fig)

    # Fig 3 — pure-OV vs mixed measures
    fig, ax = plt.subplots(figsize=(9.0, 4.3), dpi=200)
    mets = [("attn_on_answer", "attention on\nthe answer", "QK"),
            ("v_norm_at_answer", "‖v‖ at the\nanswer", "OV"),
            ("per_token_write_norm", "per-token\nwrite norm", "OV"),
            ("per_token_logit_effect", "per-token\nlogit effect", "OV"),
            ("alignment_from_answer", "write\ndirection", "OV"),
            ("write_norm_from_answer", "Σ aₜvₜ\nwrite norm", "mixed")]
    cols = {"QK": "#2f6f4f", "OV": "#8a4fbf", "mixed": "#999"}
    x = np.arange(len(mets)); w = .2
    for j, (L, h) in enumerate([(13, 2), (13, 13), (14, 7), (15, 11)]):
        v = [float(ov[(ov.metric == m) & (ov.layer == L) & (ov["head"] == h)].rel_change.iloc[0]) * 100
             for m, _, _ in mets]
        ax.bar(x + (j - 1.5) * w, v, w, color=[cols[k[2]] for k in mets],
               alpha=[.55, .7, .85, 1.0][j], edgecolor="white", linewidth=.4)
    ax.axhline(0, color="#555", lw=.9); ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in mets], fontsize=8)
    ax.set_ylabel("relative change, SFT vs Base (%)")
    for k, c in cols.items():
        ax.bar([np.nan], [np.nan], color=c, label={"QK": "QK side", "OV": "OV side",
                                                   "mixed": "mixed a·v (confounded)"}[k])
    ax.set_title("Figure 3 — what actually changed, per head (4 bars = the 4 causal heads)\n"
                 "the OV side moves 2–6%; the QK side moves 21–45%. The 'write norm' column is a "
                 "norm of an attention-weighted sum and is not an OV measure.",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.18, lw=.6, axis="y")
    fig.savefig(out / f"{a.tag}_fig3_what_changed.png", bbox_inches="tight"); plt.close(fig)

    # Fig 4 — removing the answer-conditioned write
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=200)
    arms = [("renorm_answer", "remove the\nanswer-conditioned write"),
            ("renorm_random", "same, on a random\nspan of equal length"),
            ("renorm_ctrlhd", "same, on\nnull heads")]
    x = np.arange(len(arms))
    for j, st in enumerate(("base", "sft")):
        v, lo, hi = [], [], []
        for arm, _ in arms:
            r = awa[(awa.stage == st) & (awa.arm == arm)].iloc[0]
            v.append(r.C); lo.append(r.C - r.ci_low); hi.append(r.ci_high - r.C)
        axes[0].bar(x + (j - .5) * .36, v, .36, yerr=[lo, hi], capsize=3, color=C[st],
                    label={"base": "Base", "sft": "SFT"}[st])
    axes[0].set_xticks(x); axes[0].set_xticklabels([a_[1] for a_ in arms], fontsize=8)
    axes[0].set_ylabel("$C = M_{\\mathrm{ablated}} - M_{\\mathrm{native}}$")
    axes[0].axhline(0, color="#555", lw=.9); axes[0].legend(fontsize=8.5, frameon=False)
    axes[0].set_title("restores preference for the truth", fontsize=9.5, loc="left")
    g = cross.set_index("arm")
    x2 = np.arange(len(arms))
    axes[1].bar(x2, [g.loc[a_[0], "sft_minus_base"] for a_ in arms],
                yerr=[[g.loc[a_[0], "sft_minus_base"] - g.loc[a_[0], "ci_low"] for a_ in arms],
                      [g.loc[a_[0], "ci_high"] - g.loc[a_[0], "sft_minus_base"] for a_ in arms]],
                capsize=3, color="#c92a2a")
    axes[1].axhline(0, color="#555", lw=.9); axes[1].set_xticks(x2)
    axes[1].set_xticklabels([a_[1] for a_ in arms], fontsize=8)
    axes[1].set_ylabel("SFT − Base (paired)")
    axes[1].set_title("and costs SFT more than Base", fontsize=9.5, loc="left")
    for ax in axes:
        ax.grid(alpha=.18, lw=.6, axis="y")
    fig.suptitle("Figure 4 — removing only what the four heads read from the mentioned answer",
                 fontsize=10.5, x=.007, ha="left", y=1.04)
    fig.savefig(out / f"{a.tag}_fig4_answer_write.png", bbox_inches="tight"); plt.close(fig)

    for p in sorted(out.glob(f"{a.tag}_fig*.png")):
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
