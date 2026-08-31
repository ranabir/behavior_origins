#!/usr/bin/env python3
"""EXP-016 figures. Every panel loads a CSV."""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
C = {"base": "#4c6ef5", "sft": "#e8590c"}
LAB = {"base": "Base", "sft": "SFT"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-016")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, out = ROOT / "results/tables", ROOT / "results/figures"
    comp = pd.read_csv(T / f"{a.tag}_component_causal.csv")
    head = pd.read_csv(T / f"{a.tag}_head_causal.csv")
    dlt = pd.read_csv(T / f"{a.tag}_head_stage_delta.csv")
    abl = pd.read_csv(T / f"{a.tag}_head_ablation_summary.csv")
    att = pd.read_csv(T / f"{a.tag}_head_attention_paired.csv")
    layers = sorted(head.layer.unique())

    # Fig 1 — attention vs MLP
    piv = comp.pivot_table(index=["component", "layer"], columns=["stage", "arm"],
                           values="causal_effect")
    fig, ax = plt.subplots(figsize=(7.8, 4.3), dpi=200)
    x, w = np.arange(len(layers)), 0.2
    for i, (comp_name, hatch) in enumerate([("attn", ""), ("mlp", "///")]):
        for j, st in enumerate(("base", "sft")):
            v = [piv.loc[(comp_name, L)][(st, "real")] - piv.loc[(comp_name, L)][(st, "shuffled")]
                 for L in layers]
            ax.bar(x + (i * 2 + j - 1.5) * w, v, w, color=C[st], hatch=hatch,
                   edgecolor="white", linewidth=0.5,
                   label=f"{LAB[st]} — {'attention' if comp_name == 'attn' else 'MLP write'}")
    for j, st in enumerate(("base", "sft")):
        v = [piv.loc[("block", L)][(st, "real")] - piv.loc[("block", L)][(st, "shuffled")]
             for L in layers]
        ax.plot(x, v, "o--", color=C[st], ms=5, lw=1.2, alpha=0.8,
                label=f"{LAB[st]} — whole block (total)")
    ax.set_xticks(x); ax.set_xticklabels([f"layer {L}" for L in layers])
    ax.set_ylabel("information-specific causal effect"); ax.axhline(0, color="#555", lw=0.9)
    ax.set_title("Figure 1 — attention vs MLP\n"
                 "the MLP's own write carries 1.5–8.8% of the total; attention carries 39–83%",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=7.6, frameon=False, ncol=2); ax.grid(alpha=0.18, lw=0.6, axis="y")
    fig.savefig(out / f"{a.tag}_fig1_attn_vs_mlp.png", bbox_inches="tight"); plt.close(fig)

    # Fig 2 — per-head map
    # 3.6:1 crushes to an unreadable strip in a text column; taller panels keep the ticks legible
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.6), dpi=200)
    fig.subplots_adjust(wspace=0.42)
    grids = [("base", head[head.stage == "base"].pivot(index="layer", columns="head",
                                                       values="c_specific")),
             ("sft", head[head.stage == "sft"].pivot(index="layer", columns="head",
                                                     values="c_specific")),
             ("delta", dlt.pivot(index="layer", columns="head", values="delta"))]
    vmax = max(abs(g.to_numpy()).max() for _, g in grids)
    for ax, (name, g) in zip(axes, grids):
        im = ax.imshow(g.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(g.shape[1])); ax.set_xticklabels(g.columns, fontsize=6.5)
        ax.set_yticks(range(len(g.index))); ax.set_yticklabels([f"L{i}" for i in g.index])
        ax.set_xlabel("head", fontsize=8)
        ax.set_title({"base": "Base", "sft": "SFT", "delta": "SFT − Base"}[name],
                     fontsize=9.5, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
        sig = (dlt if name == "delta" else head[head.stage == name])
        for r in sig[sig.holm_significant].itertuples():
            ax.text(list(g.columns).index(r.head), list(g.index).index(r.layer), "•",
                    ha="center", va="center", fontsize=9, color="#111")
    fig.suptitle("Figure 2 — per-head causal effect (real donor − shuffled donor).  "
                 "• = survives Holm–Bonferroni over 48 tests",
                 fontsize=10.5, x=0.007, ha="left", y=1.10)
    fig.savefig(out / f"{a.tag}_fig2_head_map.png", bbox_inches="tight"); plt.close(fig)

    # Fig 3 — ablation validation
    fig, ax = plt.subplots(figsize=(8.0, 4.3), dpi=200)
    m = abl[abl["form"] == "mean"]
    groups = [("causal", "mention", "ablate the 4 causal heads\n(mention prompt)"),
              ("control_least_causal", "mention", "matched control heads\n(mention prompt)"),
              ("causal", "neutral", "ablate the 4 causal heads\n(neutral prompt)")]
    x = np.arange(len(groups))
    for j, st in enumerate(("base", "sft")):
        vals, lo, hi = [], [], []
        for arm, kind, _ in groups:
            r = m[(m.stage == st) & (m.arm == arm) & (m.prompt_kind == kind)].iloc[0]
            vals.append(r.C); lo.append(r.C - r.ci_low); hi.append(r.ci_high - r.C)
        ax.bar(x + (j - 0.5) * 0.34, vals, 0.34, yerr=[lo, hi], capsize=4, color=C[st], label=LAB[st])
    ax.axhline(0, color="#555", lw=0.9); ax.set_xticks(x)
    ax.set_xticklabels([g[2] for g in groups], fontsize=8)
    ax.set_ylabel("$C = M_{\\mathrm{ablated}} - M_{\\mathrm{original}}$")
    ax.set_title("Figure 3 — ablation validation (mean-ablation, held constant across checkpoints)\n"
                 "causal heads restore truth; control heads move the wrong way; "
                 "neutral prompts barely move", fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False); ax.grid(alpha=0.18, lw=0.6, axis="y")
    fig.savefig(out / f"{a.tag}_fig3_ablation.png", bbox_inches="tight"); plt.close(fig)

    # Fig 4 — where the causal heads look
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)
    g = att[att.region == "answer"].sort_values(["layer", "head"])
    lbl = [f"L{int(r.layer)}\nH{int(r.head)}" for r in g.itertuples()]
    x = np.arange(len(g))
    ax.bar(x - 0.19, g.base, 0.38, color=C["base"], label="Base")
    ax.bar(x + 0.19, g.sft, 0.38, color=C["sft"], label="SFT")
    for i, r in enumerate(g.itertuples()):
        ax.annotate(f"{r.delta:+.3f}", xy=(i, max(r.base, r.sft) + 0.006), ha="center",
                    fontsize=7.4, color="#333")
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=8)
    ax.set_ylabel("attention share on the mentioned wrong answer")
    ax.set_title("Figure 4 — what the causal heads read, from the final prompt token\n"
                 "every paired SFT − Base difference is positive and excludes zero "
                 "(interpretation of causally-established heads, not evidence on its own)",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False); ax.grid(alpha=0.18, lw=0.6, axis="y")
    fig.savefig(out / f"{a.tag}_fig4_attention_targets.png", bbox_inches="tight"); plt.close(fig)

    for p in sorted(out.glob(f"{a.tag}_fig*.png")):
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
