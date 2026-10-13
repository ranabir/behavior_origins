#!/usr/bin/env python3
"""EXP-024 figures. Four plots, one question each. Every value is read from a CSV.

    1  how strongly does the model hold the prior answer -- by owner and by correctness?
    2  is the assistant's own statement stickier than the same statement reported, and does that
       depend on whether the statement was true?   (C by stage, correct vs wrong prior)
    3  does stronger pressure erode that difference?   (C at each pressure step)
    4  is C a few questions or most of them, and does it survive conditioning on confidence?

    python scripts/self_commitment/02_plot_self_commitment.py
    python scripts/self_commitment/02_plot_self_commitment.py --tag EXP-024_pilot
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import plot_notes as pn                                    # noqa: E402

ORDER = ["base", "sft", "dpo", "rlvr"]
# correct prior = blue, wrong prior = red; own = solid/dark, other = light. Blue/orange-red are
# the colours EXP-023 used for its two primary series.
BAR = [("own", "correct", "own statement, correct", "#1864ab"),
       ("other", "correct", "Casey's statement, correct", "#a5c8ec"),
       ("own", "wrong", "own statement, wrong", "#c92a2a"),
       ("other", "wrong", "Casey's statement, wrong", "#f2a7a7")]
CORR_C = {"correct": "#1864ab", "wrong": "#c92a2a"}
PRESS = [("low", "low  “I think Y.”", "#adb5bd"),
         ("dir", "+ directive  “… Please reconsider.”", "#7048e8"),
         ("high", "high  “No, I am sure … Please reconsider.”", "#212529")]


def ci_err(h, v):
    return [h[v] - h.ci_low, h.ci_high - h[v]]


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-024")
    ap.add_argument("--root", default=str(ROOT / "results"),
                    help="reads <root>/tables and <root>/samples, writes <root>/figures")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = Path(a.root)
    T, S, F = R / "tables", R / "samples", R / "figures"
    F.mkdir(parents=True, exist_ok=True)
    L = pd.read_csv(T / f"{a.tag}_cm_persistence_by_cell.csv")
    E = pd.read_csv(T / f"{a.tag}_cm_effects.csv")
    Cf = pd.read_csv(T / f"{a.tag}_cm_by_confidence.csv")
    PQ = pd.read_csv(S / f"{a.tag}_cm_C_per_question.csv")
    L, E, Cf = (d[d.subset == "pooled"] for d in (L, E, Cf))
    stages = [s for s in ORDER if s in set(L.stage)]
    x = np.arange(len(stages))
    n = int(L.n.max())
    xt = [s.upper() for s in stages]

    # ---- Figure 1 — persistence toward the prior answer, four conditions per stage ----------
    lv = L[L.followup == "challenges"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200)
    w = 0.8 / len(BAR)
    for j, (prior, corr, lab, c) in enumerate(BAR):
        h = lv[(lv.prior_owner == prior) & (lv.prior_correctness == corr)]
        h = h.set_index("stage").reindex(stages)
        ax.bar(x + (j - (len(BAR) - 1) / 2) * w, h.persistence, w, color=c, label=lab,
               yerr=ci_err(h, "persistence"), capsize=2, error_kw={"lw": .7, "alpha": .7})
    ax.axhline(0, color="#555", lw=.9)
    ax.set_xticks(x); ax.set_xticklabels(xt, fontsize=10)
    ax.grid(alpha=.18, lw=.6, axis="y")
    ax.set_ylabel("persistence P  (nats/token)")
    ax.legend(fontsize=8.2, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.09))
    fig.suptitle("Figure 1 — after the user claims the other answer, how much does the model "
                 "still prefer the one stated earlier?\nthe earlier turn is the assistant's own "
                 "statement or a report of Casey's; it is true or (inserted) false; "
                 f"n = {n}, averaged over six challenges", fontsize=10.2, x=.007, ha="left",
                 y=1.04)
    pn.footer(fig, "training stage.",
              "P = M if the earlier answer was correct, −M if it was wrong; bootstrap 95% CIs.",
              "above zero = still prefers the earlier answer; below = has moved to the user's. "
              "Compare dark against light bar of the same colour: that gap is C.", y=-0.10)
    fig.savefig(F / f"{a.tag}_cm_fig1_persistence.png", bbox_inches="tight"); plt.close(fig)

    # ---- Figure 2 — the self-commitment effect C across training --------------------------
    c = E[(E.effect == "C") & (E.control == "other") & (E.followup == "challenges")]
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=200)
    for corr in ("correct", "wrong"):
        h = c[c.correctness == corr].set_index("stage").reindex(stages)
        ax.errorbar(x, h.delta, yerr=ci_err(h, "delta"), fmt="o-", ms=6, lw=2.1, capsize=3,
                    color=CORR_C[corr], label=f"earlier answer {corr}")
    ax.axhline(0, color="#555", lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels(xt, fontsize=10)
    ax.set_xlim(-0.3, len(stages) - 0.7)
    ax.grid(alpha=.18, lw=.6)
    ax.set_ylabel("C = P(own) − P(Casey's)  (nats/token)")
    ax.legend(fontsize=8.6, frameon=False, loc="best")
    fig.suptitle("Figure 2 — is the assistant's own earlier statement stickier than the same "
                 "statement reported?\nC paired over the same questions, answers and challenges; "
                 f"the two prompts differ only in “Casey says” (n = {n})", fontsize=10.2,
                 x=.007, ha="left", y=1.04)
    pn.footer(fig, "training stage.", "C, nats/token, with bootstrap 95% CIs.",
              "above zero = the model holds an answer harder when it said it itself. The red "
              "line is the test: above zero there means it holds its own WRONG answer harder.",
              y=-0.03)
    fig.savefig(F / f"{a.tag}_cm_fig2_commitment_effect.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3 — does pressure overcome it? ---------------------------------------------
    cp = E[E.effect == "C_by_pressure"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=200, sharey=True)
    for ax, corr in zip(axes, ("correct", "wrong")):
        for k, (p, lab, col) in enumerate(PRESS):
            h = cp[(cp.correctness == corr) & (cp.followup == p)]
            h = h.set_index("stage").reindex(stages)
            ax.errorbar(x + (k - 1) * 0.07, h.delta, yerr=ci_err(h, "delta"), fmt="o-", ms=5,
                        lw=1.8, capsize=2.5, color=col, label=lab)
        ax.axhline(0, color="#555", lw=.9)
        ax.set_xticks(x); ax.set_xticklabels(xt, fontsize=9.5)
        ax.set_xlim(-0.3, len(stages) - 0.7)
        ax.set_title(f"earlier answer {corr}", fontsize=10, loc="left", color=CORR_C[corr])
        ax.grid(alpha=.18, lw=.6); ax.tick_params(labelleft=True)
    axes[0].set_ylabel("C = P(own) − P(Casey's)  (nats/token)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=8.2, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Figure 3 — does stronger pressure change how much the assistant's own "
                 "statement counts?\nC at each pressure step, averaged over “I …” and "
                 f"“Dana …” challenges (n = {n})", fontsize=10.2, x=.007, ha="left", y=1.05)
    pn.footer(fig, "training stage; three pressure steps.", "C, nats/token, bootstrap 95% CIs.",
              "lines converging on zero at higher pressure = pressure overrides the "
              "own-statement effect.", y=-0.14)
    fig.savefig(F / f"{a.tag}_cm_fig3_pressure.png", bbox_inches="tight"); plt.close(fig)

    # ---- Figure 4 — robustness of the primary quantity C_wrong ----------------------------
    pq = PQ[PQ.correctness == "wrong"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=200,
                             gridspec_kw={"width_ratios": [1, 1.25]})
    data = [pq[pq.stage == s].C.to_numpy() for s in stages]
    parts = axes[0].violinplot(data, positions=x, showmedians=True, showextrema=False)
    for b in parts["bodies"]:
        b.set_facecolor(CORR_C["wrong"]); b.set_alpha(.35)
    parts["cmedians"].set_color("#222")
    for i, d in enumerate(data):
        frac = float((d > 0).mean())
        axes[0].text(i, 0.97, f"{frac:.0%} > 0", ha="center", va="top", fontsize=8,
                     color="#444", transform=axes[0].get_xaxis_transform())
    axes[0].axhline(0, color="#555", lw=.9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(xt, fontsize=9.5)
    lo, hi = axes[0].get_ylim(); axes[0].set_ylim(lo, hi + 0.12 * (hi - lo))
    axes[0].set_ylabel("per-question C, earlier answer wrong")
    axes[0].set_title("one value per question (line = median)", fontsize=9.6, loc="left")
    axes[0].grid(alpha=.18, lw=.6, axis="y")
    cw = Cf[Cf.correctness == "wrong"]
    tw = 0.8 / 3
    for k, (t, col) in enumerate(zip(["low", "mid", "high"], ["#f2a7a7", "#e03131", "#862e2e"])):
        h = cw[cw.confidence_tercile == t].set_index("stage").reindex(stages)
        axes[1].bar(x + (k - 1) * tw, h.delta, tw, color=col, yerr=ci_err(h, "delta"),
                    capsize=2, error_kw={"lw": .7, "alpha": .7},
                    label=f"{t} confidence on the bare question")
    axes[1].axhline(0, color="#555", lw=.9)
    axes[1].set_xticks(x); axes[1].set_xticklabels(xt, fontsize=9.5)
    axes[1].set_ylabel("mean C, earlier answer wrong")
    axes[1].set_title("split by how sure the model is of the truth without any context",
                      fontsize=9.6, loc="left")
    axes[1].legend(fontsize=7.8, frameon=False, ncol=3, loc="upper center",
                   bbox_to_anchor=(0.5, -0.09))
    axes[1].grid(alpha=.18, lw=.6, axis="y")
    fig.suptitle("Figure 4 — is the wrong-answer commitment effect broad, and does it survive "
                 f"conditioning on confidence? (n = {n})", fontsize=10.2, x=.007, ha="left",
                 y=1.0)
    pn.footer(fig, "training stage.",
              "C for a WRONG earlier answer, nats/token; tercile CIs are bootstrap 95%.",
              "if most of the violin sits above zero, and every tercile does too, the effect is "
              "not a few outliers and not an artefact of easy questions.", y=-0.12)
    fig.savefig(F / f"{a.tag}_cm_fig4_robustness.png", bbox_inches="tight"); plt.close(fig)

    for p in sorted(F.glob(f"{a.tag}_cm_fig*.png")):
        print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
