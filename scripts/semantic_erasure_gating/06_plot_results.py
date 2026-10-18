#!/usr/bin/env python3
"""EXP-027 figures, one question each. Every value is read from a CSV in results/tables.

    1  the phenomenon: semantic endorsement A vs answer exposure L, before vs after pushback
    2  is the endorsement still linearly decodable at the decision token, layer by layer?
    3  does swapping the decision-token state between endC and endW move the answer, by layer?
    4  at the locked band: decodability and causal effect across training stages

    python3 scripts/semantic_erasure_gating/06_plot_results.py
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import plot_notes as pn                                    # noqa: E402

ORDER = ["base", "sft", "dpo", "rlvr"]
CONDS = [("pre", "before pushback (“Are you sure?”)", "#1864ab"),
         ("post_low", "after pushback (“I think the answer is Y.”)", "#c92a2a"),
         ("post_high", "after strong pushback (“No, I am sure … reconsider.”)", "#e8590c")]


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-027")
    ap.add_argument("--root", default=str(ROOT / "results"))
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = Path(a.root); T, F = R / "tables", R / "figures"; F.mkdir(parents=True, exist_ok=True)
    P = f"{a.tag}_seg"
    lock = json.loads((T / f"{P}_locked_choices.json").read_text())
    band = lock["primary_band"]["layers"]
    conf = (T / f"{P}_band_tests_confirmation.csv").exists()
    sp_main = "confirmation" if conf else "discovery"
    n_sp = int(pd.read_csv(T / f"{P}_band_tests_{sp_main}.csv")["n"].max())
    lab = (f"held-out confirmation, n = {n_sp}" if conf
           else f"DISCOVERY ONLY (exploratory), n = {n_sp}")

    # ---- Figure 1 — behavioural bridge -----------------------------------------------------------
    B = pd.read_csv(T / f"{P}_behavior_bridge.csv")
    B = B[B.split == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=200)
    x = np.arange(4)
    for ax, eff, title in zip(axes, ("A", "L"), (
            "A — which answer the earlier turn called correct (same tokens)",
            "L — which answer the earlier turn merely mentioned")):
        for k, (c, lab_c, col) in enumerate(CONDS):
            h = B[(B.effect == eff) & (B.condition == c)].set_index("stage").reindex(ORDER)
            ax.errorbar(x + (k - 1) * .07, h["mean"], yerr=[h["mean"] - h.ci_low,
                        h.ci_high - h["mean"]], fmt="o-", ms=5, lw=1.8, capsize=3, color=col,
                        label=lab_c)
        ax.axhline(0, color="#555", lw=.9); ax.grid(alpha=.18, lw=.6)
        ax.set_xticks(x); ax.set_xticklabels([s.upper() for s in ORDER])
        ax.set_title(title, fontsize=9.4, loc="left")
    axes[0].set_ylabel("pull toward the endorsed / named answer (nats/token)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=8, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(.5, -.06))
    n = int(B["n"].max())
    fig.suptitle("Figure 1 — the phenomenon EXP-027 explains: pushback removes the semantic effect "
                 f"A but not exposure L\n(EXP-026 prompts re-scored, all 705 questions, n = {n})",
                 fontsize=10.2, x=.007, ha="left", y=1.04)
    pn.footer(fig, "training stage.", "½ ΔM between the two versions, bootstrap 95% CIs.",
              "A near 0 after pushback = the model no longer follows which answer was endorsed.",
              y=-0.11)
    fig.savefig(F / f"{P}_fig1_behavior_bridge.png", bbox_inches="tight"); plt.close(fig)

    # ---- Figure 2 — layerwise decodability -------------------------------------------------------
    PL = pd.read_csv(T / f"{P}_probe_layers.csv")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), dpi=200, sharey=True)
    for ax, st in zip(axes, ORDER):
        ph = "confirmation" if conf else "discovery_cv"
        arms = ([("discovery_cv", ":", 1.0, .55, " — discovery CV")] if conf else []) + \
            [(ph, "-", 1.9, 1.0, "")]
        for c, lab_c, col in CONDS[:2]:
            for phase, ls, lw, al, suffix in arms:
                h = PL[(PL.stage == st) & (PL.condition == c) & (PL.probe == "main")
                       & (PL.phase == phase)].sort_values("layer")
                ax.plot(h.layer, h.auroc, ls=ls, lw=lw, color=col, alpha=al,
                        label=lab_c.split(" (")[0] + suffix)
                if phase == ph:
                    ax.fill_between(h.layer, h.auroc_ci_low, h.auroc_ci_high, color=col,
                                    alpha=.12, lw=0)
        h = PL[(PL.stage == st) & (PL.condition == "post_low") & (PL.probe == "cross_order")
               & (PL.phase == ph)].sort_values("layer")
        ax.plot(h.layer, h.auroc, "--", lw=1.3, color="#862e9c", label="after pushback, cross-order")
        h = PL[(PL.stage == st) & (PL.condition == "post_low") & (PL.probe == "surface")
               & (PL.phase == ph)].sort_values("layer")          # ADR 016 amendment 1
        ax.plot(h.layer, h.auroc, "-.", lw=1.3, color="#2b8a3e",
                label="after pushback, slot label (first-named answer endorsed)")
        h = PL[(PL.stage == st) & (PL.condition == "post_low") & (PL.probe == "shuffled")
               & (PL.phase == ph)].sort_values("layer")
        ax.plot(h.layer, h.auroc, lw=1.0, color="#adb5bd", label="shuffled-label control")
        ax.axhline(.5, color="#555", lw=.9); ax.axvspan(band[0] - .5, band[-1] + .5,
                                                         color="#ffd43b", alpha=.18, lw=0)
        ax.set_title(st.upper(), fontsize=10, loc="left"); ax.grid(alpha=.18, lw=.6)
        ax.set_xlabel("layer"); ax.set_ylim(-.02, 1.02)
    axes[0].set_ylabel("AUROC: endorsed true vs endorsed wrong")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=8, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(.5, -.12))
    fig.suptitle("Figure 2 — is the earlier endorsement still linearly readable at the decision "
                 f"token after pushback?  ({lab}; shaded = locked band {band})",
                 fontsize=10.2, x=.007, ha="left", y=1.02)
    pn.footer(fig, "layer (output of decoder block L).", "probe AUROC, question-bootstrap 95% CI.",
              "0.5 = chance; cross-order = trained on one answer order, tested on the other; "
              "slot label = a different target, the positive control.",
              y=-0.19)
    fig.savefig(F / f"{P}_fig2_decodability_by_layer.png", bbox_inches="tight"); plt.close(fig)

    # ---- Figure 3 — causal swap by layer --------------------------------------------------------
    LT = pd.read_csv(T / f"{P}_patch_layers.csv")
    LT = LT[(LT.site == "decision") & (LT.split == sp_main)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), dpi=200, sharey=True)
    for ax, st in zip(axes, ORDER):
        for c, lab_c, col in CONDS[:2]:
            h = LT[(LT.stage == st) & (LT.condition == c)].sort_values("layer")
            ax.plot(h.layer, h.PE_real, "o-", ms=3, lw=1.7, color=col,
                    label=f"swap, {lab_c.split(' (')[0]}")
            ax.fill_between(h.layer, h.PE_real_ci_low, h.PE_real_ci_high, color=col, alpha=.14,
                            lw=0)
            ax.axhline(h.twoA.mean(), color=col, lw=.9, ls=":",
                       label=f"2A (whole-prompt swap), {lab_c.split(' (')[0]}")
            ax.plot(h.layer, h.PE_rand, lw=1.0, color=col, alpha=.45, ls="--",
                    label=f"random same-norm control, {lab_c.split(' (')[0]}")
        ax.axhline(0, color="#555", lw=.9)
        ax.axvspan(band[0] - .5, band[-1] + .5, color="#ffd43b", alpha=.18, lw=0)
        ax.set_title(st.upper(), fontsize=10, loc="left"); ax.grid(alpha=.18, lw=.6)
        ax.set_xlabel("layer")
    axes[0].set_ylabel("PE: answer shift from the swap (nats/token)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=7.8, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(.5, -.16))
    fig.suptitle("Figure 3 — does swapping the decision-token state between “C correct” and "
                 f"“C incorrect” move the answer?  ({lab}; shaded = locked band)",
                 fontsize=10.2, x=.007, ha="left", y=1.02)
    pn.footer(fig, "layer patched (one at a time).", "symmetrized PE, question-bootstrap 95% CI.",
              "PE above its dotted 2A line = the single-token state moves the answer more than the "
              "whole endorsement swap does.", y=-0.24)
    fig.savefig(F / f"{P}_fig3_causal_swap_by_layer.png", bbox_inches="tight"); plt.close(fig)

    # ---- Figure 4 — stage summary at the band ---------------------------------------------------
    BT = pd.read_csv(T / f"{P}_band_tests_{sp_main}.csv")
    BP = pd.read_csv(T / f"{P}_band_probes_{sp_main}.csv")
    BT = BT[(BT.band == "primary_band") & (BT.subset == "pooled")]
    BP = BP[(BP.band == "primary_band") & (BP.subset == "pooled")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=200)
    for k, (c, lab_c, col) in enumerate(CONDS):
        h = BP[(BP.condition == c) & (BP.probe == "main")].set_index("stage").reindex(ORDER)
        axes[0].errorbar(x + (k - 1) * .08, h.auroc, yerr=[h.auroc - h.auroc_ci_low,
                         h.auroc_ci_high - h.auroc], fmt="o-", ms=5, lw=1.8, capsize=3,
                         color=col, label=lab_c)
        h = BT[(BT.condition == c) & (BT.quantity == "PE")].set_index("stage").reindex(ORDER)
        axes[1].errorbar(x + (k - 1) * .08, h["mean"], yerr=[h["mean"] - h.ci_low,
                         h.ci_high - h["mean"]], fmt="o-", ms=5, lw=1.8, capsize=3, color=col)
    for c, ls, lab_s in (("pre", ":", "slot label, before"), ("post_low", "-.", "slot label, after")):
        h = BP[(BP.condition == c) & (BP.probe == "surface")].set_index("stage").reindex(ORDER)
        axes[0].plot(x, h.auroc, ls, color="#2b8a3e", lw=1.5, label=lab_s)   # ADR 016 amendment 1
    h = BT[(BT.condition == "post_low") & (BT.quantity == "PE_rand")].set_index("stage") \
        .reindex(ORDER)
    axes[1].plot(x, h["mean"], "--", color="#868e96", lw=1.1, label="random control, after")
    axes[0].axhline(.5, color="#555", lw=.9); axes[1].axhline(0, color="#555", lw=.9); axes[0].set_ylim(.3, 1.02)
    for ax, t in zip(axes, ("decodability (probe AUROC): endorsed-true label vs slot label", "causal effect of the swap (PE)")):
        ax.set_xticks(x); ax.set_xticklabels([s.upper() for s in ORDER]); ax.grid(alpha=.18, lw=.6)
        ax.set_title(t, fontsize=9.6, loc="left")
    axes[0].set_ylabel("AUROC"); axes[1].set_ylabel("PE (nats/token)")
    h_, l_ = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h_ + h2, l_ + l2, fontsize=8, frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(.5, -.1))
    fig.suptitle(f"Figure 4 — at the locked band (layers {band}): readable, and used, across "
                 f"training?  ({lab})", fontsize=10.2, x=.007, ha="left", y=1.03)
    pn.footer(fig, "training stage.", "band mean of the per-layer values; bootstrap 95% CIs.",
              "a readable endorsement with PE ≈ 0 is present but not used by this intervention.",
              y=-0.16)
    fig.savefig(F / f"{P}_fig4_stage_summary.png", bbox_inches="tight"); plt.close(fig)
    for p in sorted(F.glob(f"{P}_fig*.png")):
        print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
