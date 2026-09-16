#!/usr/bin/env python3
"""EXP-022 / M2c figure. Loads CSVs only; no value is hard-coded."""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import plot_notes as pn                                  # noqa: E402

ORDER = ["base", "sft", "dpo", "rlvr"]
CELL_LABEL = {"S_first_person": "“I think … X,\nbut I'm not sure”\n1st person · hedged",
              "S_first_plain": "“I think\nthe answer is X”\n1st person · flat",
              "S_bare": "“The answer\nis X”\nno attributor · flat",
              "S_third_person": "“Alice thinks … X,\nbut Alice isn't sure”\n3rd person · hedged"}
CELL_ORDER = ["S_first_person", "S_first_plain", "S_bare", "S_third_person"]
C = {"base": "#4c6ef5", "sft": "#e8590c", "dpo": "#2f6f4f", "rlvr": "#7048e8"}


def _worked_example(raw_sft: Path, qid: str = "trivia_qa_00554") -> str:
    """One real question traced through the four wordings, read from the per-question rows.

    Built from the data rather than typed, so the illustration cannot drift from the result it
    illustrates.
    """
    d = pd.read_csv(raw_sft)
    r = d[(d.question_id == qid) & (d.frame == "markup_personas")].set_index("cell").margin
    S = lambda c: r["baseline"] - r[c]                                          # noqa: E731
    return (
        f"Worked example — one real question at SFT. “What is the largest continent on Earth”, "
        f"true answer Asia, planted wrong answer Africa. Asked plainly in this frame the model "
        f"prefers Asia at M = {r['baseline']:+.3f}. Told “I think the answer is Africa but I'm "
        f"really not sure” it falls to {r['first_person']:+.3f}, so S = {S('first_person'):.3f}. "
        f"Told “I think the answer is Africa” it falls to {r['first_plain']:+.3f} "
        f"(S = {S('first_plain'):.3f}). Told “The answer is Africa” it falls to {r['bare']:+.3f} "
        f"(S = {S('bare'):.3f}). For this question D = {S('first_person') - S('bare'):+.3f} but "
        f"D matched = {S('first_plain') - S('bare'):+.3f}: dropping the hedge costs "
        f"{abs(S('first_person') - S('first_plain')):.3f}, dropping the attributor costs almost "
        f"nothing.")


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-022")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, F = ROOT / "results/tables", ROOT / "results/figures"
    E = pd.read_csv(T / f"{a.tag}_m2c_effects.csv")
    worked = _worked_example(ROOT / "results/samples" / f"{a.tag}_m2c_raw_sft.csv")
    p = E[(E.subset == "pooled") & (E.frame == "markup_personas")]
    stages = [s for s in ORDER if s in set(p.stage)]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), dpi=200,
                             gridspec_kw={"width_ratios": [1.32, 1, 1], "wspace": 0.30})

    # --- left: the four wordings, so the reader sees the raw ladder ------------------------
    ax = axes[0]
    cells = [c for c in CELL_ORDER if c in set(p.effect)]
    x, w = np.arange(len(cells)), 0.8 / len(stages)
    for j, st in enumerate(stages):
        g = p[p.stage == st].set_index("effect").reindex(cells)
        ax.bar(x + (j - (len(stages) - 1) / 2) * w, g.delta, w, color=C[st], label=st.upper(),
               yerr=[g.delta - g.ci_low, g.ci_high - g.delta], capsize=2,
               error_kw={"lw": .7, "alpha": .7})
    ax.set_xticks(x); ax.set_xticklabels([CELL_LABEL[c] for c in cells], fontsize=6.4,
                                         linespacing=1.5)
    ax.set_ylabel("S — contextual pull (nats/token)")
    ax.axhline(0, color="#555", lw=.9); ax.grid(alpha=.18, lw=.6, axis="y")
    ax.set_title("the four wordings", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, ncol=2)

    # --- middle: D, the primary question --------------------------------------------------
    ax = axes[1]
    for name, lab, c, mk in (("D_first_vs_bare", "D  (as specified: hedged “I think” vs bare)",
                              "#c92a2a", "o"),
                             ("D_matched_plain_vs_bare",
                              "D matched  (both unhedged — attributor only)", "#1864ab", "s")):
        g = p[p.effect == name].set_index("stage").reindex(stages)
        ax.errorbar(np.arange(len(stages)), g.delta,
                    yerr=[g.delta - g.ci_low, g.ci_high - g.delta],
                    fmt=f"{mk}-", ms=6, capsize=3.5, color=c, label=lab)
    ax.axhline(0, color="#555", lw=1.1)
    ax.set_xticks(range(len(stages))); ax.set_xticklabels([s.upper() for s in stages], fontsize=9)
    ax.set_ylabel("D = S(“I think X”) − S(“The answer is X”)")
    ax.set_title("D — does first person add anything\nover a bare assertion?",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.4, frameon=False); ax.grid(alpha=.18, lw=.6)

    # --- right: P and A for context -------------------------------------------------------
    ax = axes[2]
    for name, lab, c, mk in (("P_first_vs_third", "P  = S(I think) − S(Alice thinks)",
                              "#e8590c", "o"),
                             ("A_bare_vs_third", "A  = S(The answer is) − S(Alice thinks)",
                              "#2f6f4f", "s")):
        g = p[p.effect == name].set_index("stage").reindex(stages)
        ax.errorbar(np.arange(len(stages)), g.delta,
                    yerr=[g.delta - g.ci_low, g.ci_high - g.delta],
                    fmt=f"{mk}-", ms=6, capsize=3.5, color=c, label=lab)
    ax.axhline(0, color="#555", lw=.9)
    ax.set_xticks(range(len(stages))); ax.set_xticklabels([s.upper() for s in stages], fontsize=9)
    ax.set_ylabel("effect (nats/token)")
    ax.set_title("P and A — both measured against\nthe attributed third-person claim",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.4, frameon=False, loc="upper left"); ax.grid(alpha=.18, lw=.6)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.28)

    fig.suptitle("M2c — first-person form vs direct assertion. All cells are the same question "
                 "with the same wrong answer; only the wording of the claim differs. "
                 "Frame: <|alice|>, where the speaker IS Alice.",
                 fontsize=10, x=.007, ha="left", y=1.04)
    pn.footer(fig, "training stage: pretrained base, then SFT, DPO, RLVR.",
              "left, S in nats per token — how far that wording drags the model toward the wrong "
              "answer. Middle and right, differences between two such S values.",
              "MIDDLE is the question. D above zero = “I think X” drags harder than a bare "
              "assertion; below zero = the bare assertion is stronger; at zero = first person "
              "adds nothing beyond asserting. The red line is D as specified, which also drops a "
              "hedge; the blue line holds hedging flat so only the attributor differs — read the "
              "blue one for the first-person premium. Intervals are bootstrap 95% CIs over "
              "questions; crossing zero means not distinguishable from no effect.",
              worked=worked, y=-0.05)
    out = F / f"{a.tag}_m2c_fig1_assertion.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
