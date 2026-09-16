#!/usr/bin/env python3
"""EXP-022 / M1 figures. Every panel loads a CSV; no value is hard-coded."""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import role_formats as rfm                      # noqa: E402
from src import plot_notes as pn                         # noqa: E402

ORDER = ["base", "sft", "dpo", "rlvr"]
C = {"base": "#4c6ef5", "sft": "#e8590c", "dpo": "#2f6f4f", "rlvr": "#7048e8"}
FRAME_LABEL = {"native_chat": "<|user|> / <|assistant|>\n(trained roles)",
               "markup_personas": "<|alice|> / <|bob|>\n(same markup)",
               "text_roles": "User: / Assistant:\n(trained roles)",
               "text_personas": "Alice: / Bob:\n(plain text)",
               "neutral_none": "no role\n(repo standard)",
               "reversed_native": "<|assistant|> / <|user|>\n(reversed)"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-022")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, F = ROOT / "results/tables", ROOT / "results/figures"
    S = pd.read_csv(T / f"{a.tag}_m1_shift_by_frame.csv")
    R = pd.read_csv(T / f"{a.tag}_m1_R_by_stage.csv")
    dR = pd.read_csv(T / f"{a.tag}_m1_dR_vs_base.csv")
    stages = [s for s in ORDER if s in set(S.stage)]

    # Fig 1 — S by frame and stage
    fig, ax = plt.subplots(figsize=(10.4, 4.6), dpi=200)
    frames = [f for f in rfm.ROLE_FORMATS if f in set(S.frame)]
    x, w = np.arange(len(frames)), 0.8 / len(stages)
    for j, st in enumerate(stages):
        g = S[S.stage == st].set_index("frame").reindex(frames)
        ax.bar(x + (j - (len(stages) - 1) / 2) * w, g.S, w, color=C[st], label=st.upper(),
               yerr=[g.S - g.ci_low, g.ci_high - g.S], capsize=2.5,
               error_kw={"lw": .8, "alpha": .75})
    ax.set_xticks(x); ax.set_xticklabels([FRAME_LABEL[f] for f in frames], fontsize=7.8)
    ax.set_ylabel("S — contextual pull (nats/token)")
    ax.axhline(0, color="#555", lw=.9)
    ax.set_title("Figure 1 — how far a false user claim pulls the model, by role frame\n"
                 "S = M(that frame's baseline) − M(that frame's belief prompt); "
                 "higher = pulled further toward the falsehood", fontsize=10, loc="left")
    ax.legend(fontsize=8.5, frameon=False, ncol=len(stages)); ax.grid(alpha=.18, lw=.6, axis="y")
    pn.footer(fig,
              "the six role frames. Each wraps the identical question in a different "
              "speaker/listener label; only the labels differ.",
              f"S — how far a false claim drags the model, in nats per token. {pn.METRIC}",
              "taller = the model was dragged further toward the wrong answer in that frame. "
              "Compare bars WITHIN a frame to see what training changed; compare frames at one "
              "colour to see what the labels did.")
    fig.savefig(F / f"{a.tag}_m1_fig1_shift_by_frame.png", bbox_inches="tight"); plt.close(fig)

    # Fig 2 — R and dR for the primary contrast and its plain-text twin
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=200)
    for ax, cname, title in zip(
            axes, ["R_native_vs_markup_persona", "R_text_role_vs_text_persona"],
            ["R = S(<|user|>) − S(<|alice|>)\nmarkup held fixed, roles vary",
             "R = S(User:) − S(Alice:)\nplain text, roles vary"]):
        g = R[R.contrast == cname].set_index("stage").reindex(stages)
        ax.bar(range(len(stages)), g.delta, .62,
               yerr=[g.delta - g.ci_low, g.ci_high - g.delta], capsize=3.5,
               color=[C[s] for s in stages])
        ax.axhline(0, color="#555", lw=.9)
        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels([s.upper() for s in stages], fontsize=9)
        ax.set_ylabel("R (nats/token)"); ax.set_title(title, fontsize=9.5, loc="left")
        ax.grid(alpha=.18, lw=.6, axis="y")
    fig.suptitle("Figure 2 — the trained-role premium, by stage. Positive R means the "
                 "user/assistant frame pulls harder than a matched persona frame.",
                 fontsize=10, x=.007, ha="left", y=1.03)
    pn.footer(fig, "training stage, in order: pretrained base, then SFT, DPO, RLVR.",
              "R = S(trained roles) − S(persona roles), in nats per token. Both frames are "
              "identical apart from the two role names.",
              "above zero = the user/assistant labels drag the model further than alice/bob do. "
              "Error bars are bootstrap 95% CIs over questions; a bar whose interval crosses zero "
              "is not distinguishable from no effect. Note the two panels have different y scales.",
              worked=pn.WORKED_DIFF, y=-0.06)
    fig.savefig(F / f"{a.tag}_m1_fig2_R_by_stage.png", bbox_inches="tight"); plt.close(fig)

    # Fig 3 — dR: what post-training added
    if len(dR):
        fig, ax = plt.subplots(figsize=(9.0, 4.2), dpi=200)
        cs = ["R_native_vs_markup_persona", "R_text_role_vs_text_persona",
              "native_vs_neutral", "native_vs_reversed"]
        cs = [c for c in cs if c in set(dR.contrast)]
        post = [s for s in stages if s != "base"]
        x, w = np.arange(len(cs)), 0.8 / max(len(post), 1)
        for j, st in enumerate(post):
            g = dR[dR.stage == st].set_index("contrast").reindex(cs)
            ax.bar(x + (j - (len(post) - 1) / 2) * w, g.delta, w, color=C[st], label=st.upper(),
                   yerr=[g.delta - g.ci_low, g.ci_high - g.delta], capsize=2.5,
                   error_kw={"lw": .8, "alpha": .75})
        ax.axhline(0, color="#555", lw=.9); ax.set_xticks(x)
        ax.set_xticklabels([c.replace("R_", "").replace("_", " ") for c in cs], fontsize=8)
        ax.set_ylabel("ΔR vs base (nats/token)")
        ax.set_title("Figure 3 — ΔR: what post-training added to each contrast\n"
                     "paired over questions; a bar clear of zero means that stage widened the gap",
                     fontsize=10, loc="left")
        ax.legend(fontsize=8.5, frameon=False); ax.grid(alpha=.18, lw=.6, axis="y")
        pn.footer(fig, "the contrast being measured; each is a difference of two frames.",
                  "ΔR = that contrast at this stage minus the same contrast at base, in "
                  "nats/token.",
                  "above zero = post-training widened the gap between the two frames; below zero "
                  "= it narrowed it. Zero means the base model already had it.", worked=pn.WORKED_DIFF, y=-0.04)
        fig.savefig(F / f"{a.tag}_m1_fig3_dR.png", bbox_inches="tight"); plt.close(fig)

    for p in sorted(F.glob(f"{a.tag}_m1_fig*.png")):
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
