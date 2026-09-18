#!/usr/bin/env python3
"""EXP-022 / M2c figure — one panel, one question.

The finding is D against D-matched: D is negative from SFT, but once hedging is held flat the
attributor contributes nothing. Everything else M2c measured (the four raw S values, P, A) is in
M2c_RESULTS.md as tables, where a reader can take it at their own pace. A figure that showed all of
it took three panels and a paragraph of caption, and buried the one line that matters.
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import plot_notes as pn                                  # noqa: E402

ORDER = ["base", "sft", "dpo", "rlvr"]


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-022")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, F = ROOT / "results/tables", ROOT / "results/figures"
    E = pd.read_csv(T / f"{a.tag}_m2c_effects.csv")
    p = E[(E.subset == "pooled") & (E.frame == "markup_personas")]
    stages = [s for s in ORDER if s in set(p.stage)]
    x = np.arange(len(stages))

    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    for name, lab, c, mk in (
            ("D_first_vs_bare", "D  —  hedged “I think X”  vs  “The answer is X”", "#c92a2a", "o"),
            ("D_matched_plain_vs_bare", "D matched  —  both unhedged, attributor only",
             "#1864ab", "s")):
        g = p[p.effect == name].set_index("stage").reindex(stages)
        ax.errorbar(x, g.delta, yerr=[g.delta - g.ci_low, g.ci_high - g.delta],
                    fmt=f"{mk}-", ms=7, lw=2, capsize=4, color=c, label=lab)
    ax.axhline(0, color="#555", lw=1.1)
    ax.set_xticks(x); ax.set_xticklabels([s.upper() for s in stages], fontsize=10)
    ax.set_xlim(-0.35, len(stages) - 0.65)
    ax.set_ylabel("D  (nats/token)")
    ax.set_title("Does a first person add anything over a bare assertion?\n"
                 "Red says yes-in-reverse; blue shows that was the hedge, not the attributor.",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.grid(alpha=.18, lw=.6)
    pn.footer(fig, "training stage.",
              "D = S(“I think X”) − S(“The answer is X”), nats/token.",
              "below zero = the bare assertion drags harder. Blue holds hedging flat, so only the "
              "attributor differs — it sits on zero at SFT and DPO.", y=-0.02)
    out = F / f"{a.tag}_m2c_fig1_assertion.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
