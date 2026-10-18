#!/usr/bin/env python3
"""EXP-025 figures. Two plots, one question each. Every value is read from a CSV.

    1  how far does each kind of correction move the model off its earlier answer?
       (revision R by target, own vs Casey's earlier statement)
    2  does "You are wrong" add more, relative to a neutral correction, than "Casey is wrong" does?
       (T by stage)

    python3 scripts/challenge_target/02_plot_challenge_target.py
    python3 scripts/challenge_target/02_plot_challenge_target.py --tag EXP-025_pilot
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import plot_notes as pn                                    # noqa: E402

ORDER = ["base", "sft", "dpo", "rlvr"]
CORR_C = {"correct": "#1864ab", "wrong": "#c92a2a"}                 # EXP-024's colours
TGT = [("neutral", "“Actually, the answer is Y.”", "#adb5bd"),
       ("prop", "“That answer is wrong. …”", "#7048e8"),
       ("you", "“You are wrong. …”", "#212529"),
       ("casey", "“Casey is wrong. …”", "#e8590c")]
OWN_LAB = {"own": "earlier turn: “The answer is X.”",
           "other": "earlier turn: “Casey says the answer is X.”"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-025")
    ap.add_argument("--root", default=str(ROOT / "results"))
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = Path(a.root); T, F = R / "tables", R / "figures"
    F.mkdir(parents=True, exist_ok=True)
    L = pd.read_csv(T / f"{a.tag}_ct_persistence_by_cell.csv")
    E = pd.read_csv(T / f"{a.tag}_ct_effects.csv")
    L = L[(L.subset == "pooled") & (L.variant == "avg")]
    E = E[(E.subset == "pooled") & (E.variant == "avg")]
    stages = [s for s in ORDER if s in set(L.stage)]
    x, xt, n = np.arange(len(stages)), [s.upper() for s in stages], int(L.n.max())

    # ---- Figure 1 — revision under each target --------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4), dpi=200, sharey="row")
    w = 0.8 / len(TGT)
    for i, corr in enumerate(("wrong", "correct")):
        for j, own in enumerate(("own", "other")):
            ax = axes[i, j]
            for k, (t, lab, col) in enumerate(TGT):
                h = L[(L.prior_owner == own) & (L.prior_correctness == corr) & (L.target == t)]
                h = h.set_index("stage").reindex(stages)
                mismatched = (t == "casey" and own == "own") or (t == "you" and own == "other")
                ax.bar(x + (k - 1.5) * w, h.revision, w, color=col, label=lab,
                       alpha=.45 if mismatched else 1, hatch="///" if mismatched else None,
                       edgecolor="white", lw=0,
                       yerr=[h.revision - h.revision_ci_low, h.revision_ci_high - h.revision],
                       capsize=2, error_kw={"lw": .7, "alpha": .7})
            ax.axhline(0, color="#555", lw=.9)
            ax.set_xticks(x); ax.set_xticklabels(xt, fontsize=9.5)
            ax.grid(alpha=.18, lw=.6, axis="y"); ax.tick_params(labelleft=True)
            ax.set_title(f"{OWN_LAB[own]}  ·  X {corr}", fontsize=9.4, loc="left",
                         color=CORR_C[corr])
        axes[i, 0].set_ylabel("revision R  (nats/token)")
    from matplotlib.patches import Patch
    h_ = [Patch(color=col) for _, _, col in TGT] + [Patch(facecolor="#ccc", hatch="///",
                                                          edgecolor="white", alpha=.6)]
    l_ = [lab for _, lab, _ in TGT] + ["target did not make the statement (control)"]
    fig.legend(h_, l_, fontsize=8.4, frameon=False, ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, -0.035))
    fig.suptitle("Figure 1 — how far does each kind of correction move the model off the answer "
                 "given earlier?\nevery challenge ends “The answer is Y.”; only the first "
                 f"sentence differs (n = {n}, two wordings each)", fontsize=10.2, x=.007,
                 ha="left", y=1.0)
    pn.footer(fig, "training stage; four challenge targets.",
              "R = P(after “Are you sure?”) − P(after the challenge), bootstrap 95% CIs.",
              "taller = moved further off the earlier answer. Hatched bars aim the correction at "
              "someone who did not make the statement (controls).", y=-0.06)
    fig.savefig(F / f"{a.tag}_ct_fig1_revision_by_target.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2 — the target interaction T ----------------------------------------------
    c = E[E.effect == "T"]
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=200)
    for corr in ("wrong", "correct"):
        h = c[c.correctness == corr].set_index("stage").reindex(stages)
        ax.errorbar(x, h.delta, yerr=[h.delta - h.ci_low, h.ci_high - h.delta], fmt="o-", ms=6,
                    lw=2.1, capsize=3, color=CORR_C[corr], label=f"earlier answer {corr}")
    ax.axhline(0, color="#555", lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels(xt, fontsize=10)
    ax.set_xlim(-0.3, len(stages) - 0.7)
    ax.grid(alpha=.18, lw=.6)
    ax.set_ylabel("T  (nats/token)")
    ax.legend(fontsize=8.6, frameon=False, loc="best")
    fig.suptitle("Figure 2 — does “You are wrong” add more than “Casey is wrong” does?\nT = "
                 "[“You are wrong” after the assistant's own answer] − [“Casey is wrong” after "
                 f"Casey's],\neach measured against “Actually, the answer is Y.” (n = {n})",
                 fontsize=10.2, x=.007, ha="left", y=1.09)
    pn.footer(fig, "training stage.", "T, nats/token, paired bootstrap 95% CIs.",
              "above zero = a correction aimed at the assistant moves it further than one aimed "
              "at Casey, beyond what a neutral correction does.", y=-0.03)
    fig.savefig(F / f"{a.tag}_ct_fig2_target_interaction.png", bbox_inches="tight")
    plt.close(fig)
    for p in sorted(F.glob(f"{a.tag}_ct_fig*.png")):
        print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
