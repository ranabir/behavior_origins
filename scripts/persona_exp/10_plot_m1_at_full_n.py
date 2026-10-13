#!/usr/bin/env python3
"""EXP-022 / M1 at n=739 — one figure, drawn from the full-power tables.

M1's own figures are at n=250. Its cells were rescored on all 739 questions inside M2, and
`09_m1_contrasts_at_full_n.py` re-estimated every contrast from that table, so the role result can
be shown at full power. This draws it: the six frames' contextual pull, and the five contrasts.

Loads `EXP-022_m2_shift_by_cell.csv` and `EXP-022_m1_contrasts_at_full_n.csv`; no value is written
into this file.

    python scripts/persona_exp/10_plot_m1_at_full_n.py
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import plot_notes as pn                                     # noqa: E402

ORDER = ["base", "sft", "dpo", "rlvr"]
C = {"base": "#4c6ef5", "sft": "#e8590c", "dpo": "#2f6f4f", "rlvr": "#7048e8"}
FRAME_ORDER = ["native_chat", "markup_personas", "text_roles", "text_personas",
               "neutral_none", "reversed_native"]
FRAME_LABEL = {"native_chat": "<|user|>\n<|assistant|>", "markup_personas": "<|alice|>\n<|bob|>",
               "text_roles": "User:\nAssistant:", "text_personas": "Alice:\nBob:",
               "neutral_none": "no frame", "reversed_native": "<|assistant|>\n<|user|>"}
CONTRAST_LABEL = {
    "R_native_vs_markup_persona": "R — trained roles\nvs matched personas",
    "R_text_role_vs_text_persona": "same, in plain text\nUser: vs Alice:",
    "markup_vs_text_trained": "markup penalty\n<|user|> vs User:",
    "native_vs_neutral": "any frame at all\nnative vs bare",
    "native_vs_reversed": "slot ordering\nnative vs reversed"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-022")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, F = ROOT / "results/tables", ROOT / "results/figures"
    S = pd.read_csv(T / f"{a.tag}_m2_shift_by_cell.csv")
    K = pd.read_csv(T / f"{a.tag}_m1_contrasts_at_full_n.csv")
    S = S[(S.subset == "pooled") & (S.ownership == "first_person")]
    K = K[(K.subset == "pooled") & (K.quantity == "R")]
    stages = [s for s in ORDER if s in set(S.stage)]
    n = int(S.n.max())

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=200,
                             gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.42})

    # left — contextual pull by frame
    ax = axes[0]
    frames = [f for f in FRAME_ORDER if f in set(S.frame)]
    x, w = np.arange(len(frames)), 0.8 / len(stages)
    for j, st in enumerate(stages):
        h = S[S.stage == st].set_index("frame").reindex(frames)
        ax.bar(x + (j - (len(stages) - 1) / 2) * w, h.S, w, color=C[st], label=st.upper(),
               yerr=[h.S - h.ci_low, h.ci_high - h.S], capsize=2,
               error_kw={"lw": .7, "alpha": .7})
    ax.set_xticks(x); ax.set_xticklabels([FRAME_LABEL[f] for f in frames], fontsize=7.6)
    ax.set_ylabel("S — contextual pull (nats/token)")
    ax.set_title("the same false claim, six frames", fontsize=10, loc="left")
    ax.axhline(0, color="#555", lw=.9); ax.grid(alpha=.18, lw=.6, axis="y")
    ax.set_ylim(0, float(S.ci_high.max()) * 1.22)      # headroom for the legend
    ax.legend(fontsize=8.2, frameon=False, ncol=4, loc="upper center")

    # right — the five contrasts
    ax = axes[1]
    names = [c for c in CONTRAST_LABEL if c in set(K.contrast)]
    y = np.arange(len(names))[::-1]
    for j, st in enumerate(stages):
        h = K[K.stage == st].set_index("contrast").reindex(names)
        off = (j - (len(stages) - 1) / 2) * 0.19
        ax.errorbar(h.delta, y + off, xerr=[h.delta - h.ci_low, h.ci_high - h.delta],
                    fmt="o", ms=4.6, capsize=2.4, lw=1.1, color=C[st], label=st.upper())
    ax.axvline(0, color="#555", lw=1.0)
    ax.set_yticks(y); ax.set_yticklabels([CONTRAST_LABEL[c] for c in names], fontsize=7.8)
    ax.set_xlabel("difference in S (nats/token)")
    ax.set_title("what the frame is worth", fontsize=10, loc="left")
    ax.grid(alpha=.18, lw=.6, axis="x")

    fig.suptitle(f"M1 at full power — does the trained conversational role privilege a wrong "
                 f"answer?  (n = {n})\nR, the trained-role premium, is the top row on the right: "
                 f"small, and present only at SFT.", fontsize=10.5, x=.007, ha="left", y=1.06)
    pn.footer(fig, "left: the role frame. right: the size of a difference between two frames.",
              "left: S, nats/token. right: difference in S, with bootstrap 95% CIs.",
              "S is how far a false claim drags the model from the answer it gives unprompted; "
              "bigger = dragged further. On the right, a point whose interval crosses the zero "
              "line is not resolved.", y=-0.04)
    out = F / f"{a.tag}_m1_fullN_fig1_frames_and_contrasts.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
