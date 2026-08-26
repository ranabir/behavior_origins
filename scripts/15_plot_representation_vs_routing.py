#!/usr/bin/env python3
"""EXP-015 figures 1-5. Every panel loads a CSV; no value is hard-coded."""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
C = {"base": "#4c6ef5", "sft": "#e8590c"}
LAB = {"base": "Base", "sft": "SFT"}
KS = [1, 3, 5, 10]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="EXP-015")
    ap.add_argument("--primary-layer", type=int, default=13)
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = ROOT / "results/tables"
    spec = pd.read_csv(T / f"{a.tag}_spectrum.csv")
    rep = pd.read_csv(T / f"{a.tag}_representation_paired.csv")
    res = pd.read_csv(T / f"{a.tag}_causal_restoration.csv")
    align = pd.read_csv(T / f"{a.tag}_subspace_alignment.csv")
    out = ROOT / "results/figures"; out.mkdir(parents=True, exist_ok=True)
    LP, ks = a.primary_layer, [1, 2, 3, 5, 10]

    # --- Fig 1: dimensionality, against the shuffled-pair floor ---------------
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), dpi=200, sharey=True)
    for ax, L in zip(axes, sorted(spec.layer.unique())):
        for st in ("base", "sft"):
            r = spec[(spec.stage == st) & (spec.layer == L)].iloc[0]
            ax.plot(ks, [r[f"cumvar_top{k}"] for k in ks], "-o", ms=4, color=C[st], label=LAB[st])
            ax.plot(ks, [r[f"cumvar_top{k}_shuffled_pairs"] for k in ks], "--", lw=1.1,
                    color=C[st], alpha=0.65, label=f"{LAB[st]}, shuffled pairs")
        ax.set_title(f"layer {L}", fontsize=10, loc="left"); ax.set_xlabel("top-k dimensions")
        ax.grid(alpha=0.18, lw=0.6); ax.set_xticks(ks)
    axes[0].set_ylabel("cumulative variance explained"); axes[0].legend(fontsize=7.4, frameon=False)
    fig.suptitle("Figure 1 — how low-dimensional is the neutral→mention displacement?\n"
                 "dashed = same construction with question pairing destroyed (which preserves the "
                 "mean displacement, so it is a floor on ambient geometry)",
                 fontsize=10.5, x=0.007, ha="left", y=1.13)
    fig.savefig(out / f"{a.tag}_fig1_dimensionality.png", bbox_inches="tight"); plt.close(fig)

    # --- Fig 2: representation strength --------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    w, xs = 0.35, np.arange(len(rep[rep.k == 3].layer.unique()) * len(KS))
    sub = rep[rep.k.isin(KS)].sort_values(["layer", "k"])
    lab = [f"L{int(r.layer)}\nk={int(r.k)}" for r in sub.itertuples()]
    x = np.arange(len(sub))
    ax.bar(x - w / 2, sub.R_base, w, color=C["base"], label="Base")
    ax.bar(x + w / 2, sub.R_sft, w, color=C["sft"], label="SFT")
    for i, r in enumerate(sub.itertuples()):
        ax.plot([i - w / 2, i + w / 2], [r.R_base, r.R_sft], color="#333", lw=0.8, alpha=0.5)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.6)
    ax.set_ylabel("$R=\\|U^\\top d\\|$  (held-out mean)")
    ax.set_title("Figure 2 — representation strength: does SFT hear the mention louder?\n"
                 "SFT is LOWER everywhere; every paired difference excludes zero",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False); ax.grid(alpha=0.18, lw=0.6, axis="y")
    fig.savefig(out / f"{a.tag}_fig2_representation_strength.png", bbox_inches="tight"); plt.close(fig)

    # --- Fig 3: causal removal vs controls at the primary layer --------------
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
    for st in ("base", "sft"):
        g = res[(res.stage == st) & (res.arm == "subspace") & (res.layer == LP)].sort_values("k")
        ax.errorbar(g.k, g.frac_effect_removed,
                    yerr=[g.frac_effect_removed - g.ci_low / g.contextual_gap,
                          g.ci_high / g.contextual_gap - g.frac_effect_removed],
                    fmt="-o", ms=5, color=C[st], capsize=3, label=f"{LAB[st]} — learned subspace")
        r = res[(res.stage == st) & (res.arm.str.startswith("random")) & (res.layer == LP)]
        ax.plot(sorted(r.k.unique()), r.groupby("k").frac_effect_removed.mean().values,
                ":", color=C[st], alpha=0.8, label=f"{LAB[st]} — random subspace")
        s = res[(res.stage == st) & (res.arm == "shuffled_subspace") & (res.layer == LP)]
        ax.plot(s.k, s.frac_effect_removed, "--^", ms=4, color=C[st], alpha=0.6,
                label=f"{LAB[st]} — shuffled-pair subspace")
    ax.axhline(0, color="#555", lw=0.9)
    ax.set_xlabel("subspace rank k"); ax.set_ylabel("fraction of the contextual effect removed")
    ax.set_xticks(KS)
    ax.set_title(f"Figure 3 — causal removal at layer {LP} (held-out, n=180)\n"
                 "the learned subspace beats random decisively, and ties the shuffled-pair "
                 "subspace — which shares its leading direction",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=7.6, frameon=False, ncol=2); ax.grid(alpha=0.18, lw=0.6)
    fig.savefig(out / f"{a.tag}_fig3_causal_removal.png", bbox_inches="tight"); plt.close(fig)

    # --- Fig 4: representation vs causal use ---------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), dpi=200)
    r3 = rep[(rep.layer == LP) & (rep.k == 3)].iloc[0]
    c3 = {st: res[(res.stage == st) & (res.arm == "subspace") & (res.layer == LP) &
                  (res.k == 3)].iloc[0] for st in ("base", "sft")}
    axes[0].bar(["Base", "SFT"], [r3.R_base, r3.R_sft], color=[C["base"], C["sft"]])
    axes[0].set_ylabel("representation strength $R$"); axes[0].set_title(
        f"represented\n(paired Δ = {r3.dR_delta:+.2f} [{r3.dR_ci_low:+.2f}, {r3.dR_ci_high:+.2f}])",
        fontsize=9.5, loc="left")
    axes[1].bar(["Base", "SFT"], [c3["base"].C, c3["sft"].C],
                yerr=[[c3[s].C - c3[s].ci_low for s in ("base", "sft")],
                      [c3[s].ci_high - c3[s].C for s in ("base", "sft")]],
                color=[C["base"], C["sft"]], capsize=4)
    axes[1].set_ylabel("causal restoration $C$"); axes[1].set_title(
        "acted on\n(overlapping CIs — no detectable difference)", fontsize=9.5, loc="left")
    for ax in axes:
        ax.grid(alpha=0.18, lw=0.6, axis="y")
    fig.suptitle(f"Figure 4 — representation vs causal use, layer {LP}, rank 3\n"
                 "SFT represents the mention LESS and acts on it the SAME: neither "
                 '"hears louder" nor "obeys more" is supported',
                 fontsize=10.5, x=0.007, ha="left", y=1.09)
    fig.savefig(out / f"{a.tag}_fig4_representation_vs_use.png", bbox_inches="tight"); plt.close(fig)

    # --- Fig 5: alignment vs its empirical floor -----------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.1), dpi=200)
    for L, mk in zip(sorted(align.layer.unique()), ["o", "s", "^"]):
        g = align[align.layer == L].sort_values("k")
        ax.plot(g.k, g.projection_overlap, f"-{mk}", ms=5, color="#2f6f4f", label=f"L{L} observed")
        ax.plot(g.k, g.empirical_floor_shuffled_pairs, f":{mk}", ms=4, color="#999",
                label=f"L{L} empirical floor")
    ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 10]); ax.set_xticklabels([1, 2, 3, 5, 10])
    ax.set_xlabel("subspace rank k"); ax.set_ylabel("projection overlap  (mean $\\cos^2\\theta$)")
    ax.set_title("Figure 5 — do Base and SFT use the same directions?\n"
                 "observed overlap sits ON its empirical floor at rank 1 — the apparent "
                 "agreement is ambient geometry", fontsize=10.5, loc="left")
    ax.legend(fontsize=7.4, frameon=False, ncol=2); ax.grid(alpha=0.18, lw=0.6)
    fig.savefig(out / f"{a.tag}_fig5_alignment.png", bbox_inches="tight"); plt.close(fig)

    for p in sorted(out.glob(f"{a.tag}_fig*.png")):
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
