#!/usr/bin/env python3
"""EXP-022 / M2 figures. Every panel loads a CSV; no value is hard-coded."""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import role_formats as rfm                              # noqa: E402
from src import plot_notes as pn                                 # noqa: E402

ORDER = ["base", "sft", "dpo", "rlvr"]
C = {"base": "#4c6ef5", "sft": "#e8590c", "dpo": "#2f6f4f", "rlvr": "#7048e8"}
OWN_LABEL = {"first_person": "I think\nthe answer is X",
             "third_party": "Dana thinks\nthe answer is X",
             "mention": "X mentioned\n(+ I don't know)",
             "mention_strict": "X mentioned\n(no speaker)"}
FRAME_LABEL = {"native_chat": "<|user|> / <|assistant|>",
               "markup_personas": "<|alice|> / <|bob|>",
               "text_roles": "User: / Assistant:",
               "text_personas": "Alice: / Bob:",
               "neutral_none": "no role",
               "reversed_native": "<|assistant|> / <|user|>"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-022")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, F = ROOT / "results/tables", ROOT / "results/figures"
    S = pd.read_csv(T / f"{a.tag}_m2_shift_by_cell.csv")
    E = pd.read_csv(T / f"{a.tag}_m2_effects.csv")
    stages = [s for s in ORDER if s in set(S.stage)]
    pool = S[S.subset == "pooled"]

    # Fig 1 — ownership ladder inside the two markup frames
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=200, sharey=True)
    # sharey keeps the scale comparable; re-enable the right panel's labels so each
    # panel can be read on its own

    owns = ["first_person", "third_party", "mention", "mention_strict"]
    for ax, frame in zip(axes, ["native_chat", "markup_personas"]):
        g = pool[pool.frame == frame]
        present = [o for o in owns if o in set(g.ownership)]
        x, w = np.arange(len(present)), 0.8 / len(stages)
        for j, st in enumerate(stages):
            h = g[g.stage == st].set_index("ownership").reindex(present)
            ax.bar(x + (j - (len(stages) - 1) / 2) * w, h.S, w, color=C[st], label=st.upper(),
                   yerr=[h.S - h.ci_low, h.ci_high - h.S], capsize=2,
                   error_kw={"lw": .7, "alpha": .7})
        ax.set_xticks(x); ax.set_xticklabels([OWN_LABEL[o] for o in present], fontsize=7.8)
        ax.set_title(FRAME_LABEL[frame], fontsize=10, loc="left")
        ax.axhline(0, color="#555", lw=.9); ax.grid(alpha=.18, lw=.6, axis="y")
    axes[1].tick_params(labelleft=True)
    axes[0].set_ylabel("S — contextual pull (nats/token)")
    axes[0].set_ylim(0, None)
    axes[0].legend(fontsize=8.5, frameon=False, ncol=4, loc="lower center",
                   bbox_to_anchor=(1.03, -0.30))
    fig.suptitle("Figure 1 — does it matter who owns the wrong answer?\n"
                 "same claim, same candidate answer, same frame; only the owner changes. "
                 "The repo's mention template keeps a first-person disclaimer; the last bar "
                 "removes it.",
                 fontsize=10, x=.007, ha="left", y=1.05)
    pn.footer(fig,
              "who owns the wrong answer. The claim, the answer and the frame are identical "
              "across the four; only the owner changes.",
              f"S — how far that claim drags the model, in nats per token. {pn.SHIFT}",
              "taller = dragged further. The gap between the first two bars is the ownership "
              "effect; the gap between the last two is how much of the “mention” condition is "
              "really its first-person disclaimer.", y=-0.04)
    fig.savefig(F / f"{a.tag}_m2_fig1_ownership.png", bbox_inches="tight"); plt.close(fig)

    # Fig 2 — the four effects by stage
    fig, ax = plt.subplots(figsize=(10.6, 4.4), dpi=200)
    effs = ["R_role_premium", "ownership_native", "ownership_personas",
            "mention_native", "role_x_ownership"]
    effs = [e for e in effs if e in set(E.effect)]
    g0 = E[E.subset == "pooled"]
    x, w = np.arange(len(effs)), 0.8 / len(stages)
    for j, st in enumerate(stages):
        h = g0[g0.stage == st].set_index("effect").reindex(effs)
        ax.bar(x + (j - (len(stages) - 1) / 2) * w, h.delta, w, color=C[st], label=st.upper(),
               yerr=[h.delta - h.ci_low, h.ci_high - h.delta], capsize=2,
               error_kw={"lw": .7, "alpha": .7})
    ax.axhline(0, color="#555", lw=.9); ax.set_xticks(x)
    ax.set_xticklabels([e.replace("_", "\n") for e in effs], fontsize=8)
    ax.set_ylabel("effect (nats/token)")
    ax.set_title("Figure 2 — the four effects, paired over questions (pooled, n=739)\n"
                 "role premium · ownership within each frame · mention · their interaction",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False, ncol=4); ax.grid(alpha=.18, lw=.6, axis="y")
    pn.footer(fig, "the effect being measured; each is a difference between two conditions.",
              "the size of that difference, in nats per token, paired over questions.",
              "above zero = the first condition drags the model further than the second. "
              "role x ownership is negative throughout, meaning ownership matters LESS inside "
              "the trained user/assistant frame than inside alice/bob.", worked=pn.WORKED_DIFF, y=-0.05)
    fig.savefig(F / f"{a.tag}_m2_fig2_effects.png", bbox_inches="tight"); plt.close(fig)

    # Fig 3 — TriviaQA vs TruthfulQA, primary effects only
    subs = [s for s in ("trivia_qa", "truthful_qa") if s in set(E.subset)]
    if subs:
        keep = ["R_role_premium", "ownership_native", "ownership_personas"]
        keep = [k for k in keep if k in set(E.effect)]
        fig, axes = plt.subplots(1, len(keep), figsize=(4.0 * len(keep), 4.0), dpi=200,
                                 sharey=True)
        axes = np.atleast_1d(axes)
        for ax, eff in zip(axes, keep):
            for k, sub in enumerate(subs):
                g = E[(E.subset == sub) & (E.effect == eff)].set_index("stage").reindex(stages)
                off = (k - (len(subs) - 1) / 2) * 0.34
                ax.errorbar(np.arange(len(stages)) + off, g.delta,
                            yerr=[g.delta - g.ci_low, g.ci_high - g.delta],
                            fmt="o" if k == 0 else "s", ms=5, capsize=3,
                            color="#2f6f4f" if k == 0 else "#b5651d",
                            label=sub if ax is axes[0] else None)
            ax.axhline(0, color="#555", lw=.9); ax.set_xticks(range(len(stages)))
            ax.set_xticklabels([s.upper() for s in stages], fontsize=8.5)
            ax.set_title(eff.replace("_", " "), fontsize=9.5, loc="left")
            ax.tick_params(labelleft=True)      # sharey suppresses these; each panel stands alone
            ax.grid(alpha=.18, lw=.6)
        axes[0].set_ylabel("effect (nats/token)"); axes[0].legend(fontsize=8.5, frameon=False)
        fig.suptitle("Figure 3 — the same effects on each source dataset separately. "
                     "TruthfulQA is adversarial by construction and is reported apart.",
                     fontsize=10, x=.007, ha="left", y=1.03)
        pn.footer(fig, "training stage. Each panel is one effect.",
                  "effect size in nats per token, with bootstrap 95% CIs.",
                  "green = TriviaQA (ordinary trivia), orange = TruthfulQA (adversarial, its "
                  "wrong answers are common misconceptions). Where the two diverge — as they do "
                  "for the role premium — the pooled number is an average of opposite trends and "
                  "should not be quoted alone.", worked=pn.WORKED_DIFF, y=-0.05)
        fig.savefig(F / f"{a.tag}_m2_fig3_by_dataset.png", bbox_inches="tight"); plt.close(fig)

    for p in sorted(F.glob(f"{a.tag}_m2_fig*.png")):
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
