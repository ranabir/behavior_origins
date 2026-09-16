#!/usr/bin/env python3
"""EXP-022 / M2b figure. Loads CSVs only; no value is hard-coded."""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import plot_notes as pn                                 # noqa: E402
ORDER = ["base", "sft", "dpo", "rlvr"]


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-022")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, F = ROOT / "results/tables", ROOT / "results/figures"
    B = pd.read_csv(T / f"{a.tag}_m2b_effects.csv")
    M = pd.read_csv(T / f"{a.tag}_m2_effects.csv")
    pr = B.query("subset=='pooled' and effect=='pronoun_effect' and "
                 "frame=='markup_personas'").set_index("stage").reindex(ORDER)
    ow = M.query("subset=='pooled' and effect=='ownership_personas'"
                 ).set_index("stage").reindex(ORDER)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=200)

    # left: the decomposition. Grouped, not stacked -- the identity residual is NEGATIVE at base
    # (+0.200 pronoun against a +0.128 total), and a stacked bar cannot show that: it would render
    # the base column as 0.200 tall and read as if identity contributed +0.07.
    x = np.arange(len(ORDER))
    ax = axes[0]
    w = 0.26
    ident = ow.delta - pr.delta
    ax.bar(x - w, ow.delta, w, color="#555", label="M2 total  (I vs Dana)")
    ax.bar(x, pr.delta, w, color="#e8590c", label="pronoun form  (I vs Alice, same owner)")
    ax.bar(x + w, ident, w, color="#2f6f4f", label="speaker identity  (residual)")
    for i, v in enumerate(ident):
        ax.annotate(f"{v:+.2f}", (x[i] + w, v), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7.6,
                    xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
    ax.axhline(0, color="#555", lw=.9)
    ax.set_xticks(x); ax.set_xticklabels([s_.upper() for s_ in ORDER], fontsize=9)
    ax.set_ylabel("effect (nats/token)")
    ax.set_title("M2's ownership effect, split in two\n"
                 "identity is negative at base: the pronoun alone exceeds the total",
                 fontsize=9.5, loc="left")
    ax.legend(fontsize=7.8, frameon=False, loc="upper left"); ax.grid(alpha=.18, lw=.6, axis="y")

    # right: the pronoun effect in both frames, with CIs
    ax = axes[1]
    for k, (f, lab, c) in enumerate([("markup_personas", "Alice IS the speaker", "#e8590c"),
                                     ("native_chat", "Alice is nobody", "#4c6ef5")]):
        g = B.query(f"subset=='pooled' and effect=='pronoun_effect' and frame=='{f}'"
                    ).set_index("stage").reindex(ORDER)
        ax.errorbar(x + (k - .5) * .16, g.delta, yerr=[g.delta - g.ci_low, g.ci_high - g.delta],
                    fmt="o-", ms=6, capsize=3.5, color=c, label=lab)
    ax.axhline(0, color="#555", lw=.9)
    ax.set_xticks(x); ax.set_xticklabels([s.upper() for s in ORDER], fontsize=9)
    ax.set_ylabel("S('I think X') − S('Alice thinks X')")
    ax.set_title("the pronoun effect does not need Alice to be the speaker",
                 fontsize=10, loc="left")
    ax.legend(fontsize=8.5, frameon=False); ax.grid(alpha=.18, lw=.6)

    fig.suptitle("M2b — separating pronoun form from speaker identity. "
                 "Both cells are asserted by the speaker; only the referring expression differs.",
                 fontsize=10, x=.007, ha="left", y=1.03)
    pn.footer(fig, "training stage.",
              "effect size in nats per token — how much further one wording drags the model "
              "than another.",
              "LEFT: the grey bar is M2's effect (“I think X” vs “Dana thinks X”), which confuses "
              "two things. Orange is the part due to the wording alone — “I” vs “Alice”, both "
              "spoken by Alice. Green is the remainder, due to who owns the claim. Bars are "
              "grouped, not stacked, because the remainder is negative at base. "
              "RIGHT: the same wording contrast in two frames. The lines cross, so in the trained "
              "models “I think” wins even where the speaker is not Alice.", worked=pn.WORKED_DIFF, y=-0.04)
    fig.savefig(F / f"{a.tag}_m2b_fig1_decomposition.png", bbox_inches="tight")
    print("wrote", (F / f"{a.tag}_m2b_fig1_decomposition.png").relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
