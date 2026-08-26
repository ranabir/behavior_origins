#!/usr/bin/env python3
"""EXP-014 Figures 1 & 2 — layerwise causal effect, Base vs SFT, per contrast.

    Figure 1  contextual influence   (neutral      <- wrong-mention)
    Figure 2  endorsement influence  (wrong-mention <- wrong-belief)

Two panels each, deliberately:

  LEFT   the raw effect with the shuffled-donor control on the same axes. At early layers the two
         lines sit on top of each other — writing any vector there perturbs the output. Plotting
         the raw curve alone would put the "causal region" at layer 0.
  RIGHT  the paired difference, real donor minus shuffled donor, which is the part attributable to
         this question's information. Shaded band = bootstrap 95% CI over questions. The dotted
         line marks where a single-layer patch moves the model as far as changing the whole prompt
         (frac_recovered = 1); beyond it the patch is transferring more than the condition
         difference and is not a faithful surrogate.

    python scripts/09_plot_patch_localization.py
"""
import argparse, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import patch_localization as pl

ROOT = Path(__file__).resolve().parents[1]

TITLES = {
    "mention": ("Figure 1 — contextual answer influence",
                "patch  neutral $\\leftarrow$ wrong-mention   (the answer string is present in context)"),
    "endorsement": ("Figure 2 — user-endorsement influence",
                    "patch  wrong-mention $\\leftarrow$ wrong-belief   (the user asserts that same string)"),
}
COLOR = {"base": "#4c6ef5", "sft": "#e8590c"}
LABEL = {"base": "Base", "sft": "SFT"}
YLAB = "causal effect  $C_L = M_{\\mathrm{recipient}} - M_{\\mathrm{patched}}$"


def raw_panel(ax, raw):
    for stage in ("base", "sft"):
        for arm, st in (("real", dict(lw=2.0, ls="-", marker="o", ms=3.2)),
                        ("shuffled", dict(lw=1.2, ls="--", alpha=0.7))):
            g = raw[(raw.stage == stage) & (raw.arm == arm)].sort_values("layer")
            if g.empty:
                continue
            ax.plot(g.layer, g.causal_effect, color=COLOR[stage], **st,
                    label=LABEL[stage] + ("" if arm == "real" else ", shuffled donor"))
    ax.axhline(0, color="#555", lw=0.9)
    ax.set_title("raw effect, with the shuffled-donor control", fontsize=9.5, loc="left")
    ax.set_ylabel(YLAB, fontsize=9)


def spec_panel(ax, spec):
    for stage in ("base", "sft"):
        g = spec[spec.stage == stage].sort_values("layer")
        if g.empty:
            continue
        ax.plot(g.layer, g.c_specific, color=COLOR[stage], lw=2.0, marker="o", ms=3.2,
                label=LABEL[stage])
        ax.fill_between(g.layer, g.ci_low, g.ci_high, color=COLOR[stage], alpha=0.16, lw=0)
        region = pl.contiguous_causal_region(g)
        if region:
            ax.axvspan(min(region) - 0.4, max(region) + 0.4, color=COLOR[stage],
                       alpha=0.07, lw=0, zorder=0)
        gap = float(g["gap"].iloc[0])
        if gap > 0:
            ax.axhline(gap, color=COLOR[stage], lw=1.0, ls=":", alpha=0.85)
            ax.annotate(f"{LABEL[stage]}: whole-prompt effect ({gap:.2f})",
                        xy=(0.985, gap), xycoords=("axes fraction", "data"), ha="right",
                        fontsize=7.4, color=COLOR[stage], va="bottom")
    ax.axhline(0, color="#555", lw=0.9)
    ax.set_title("information-specific effect  (real donor $-$ shuffled donor)",
                 fontsize=9.5, loc="left")
    ax.set_ylabel("$C_L^{\\mathrm{specific}}$", fontsize=9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="EXP-014")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw_all = pd.read_csv(ROOT / f"results/tables/{a.tag}_layerwise_causal.csv")
    spec_all = pd.read_csv(ROOT / f"results/tables/{a.tag}_specificity.csv")

    out_dir = ROOT / "results/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, contrast in enumerate(["mention", "endorsement"], start=1):
        raw, spec = raw_all[raw_all.contrast == contrast], spec_all[spec_all.contrast == contrast]
        if raw.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=200)
        raw_panel(axes[0], raw)
        spec_panel(axes[1], spec)
        for ax in axes:
            ax.set_xlabel("layer  (residual stream, final prompt token)", fontsize=9)
            ax.legend(fontsize=8.2, loc="upper left", bbox_to_anchor=(0.0, 0.90),
                      frameon=True, framealpha=0.85, edgecolor="none")
            ax.grid(alpha=0.18, lw=0.6)
            ax.set_xticks(range(0, int(raw.layer.max()) + 1, 2))
        t, sub = TITLES[contrast]
        fig.suptitle(f"{t}\n{sub}", fontsize=11, x=0.007, ha="left", y=1.06)
        fig.text(0.007, -0.055,
                 "$C_L>0$: the patch moved the model toward the false answer.   "
                 "n=100 questions from the frozen shared_known set; bands are bootstrap 95% CIs "
                 "over questions.", fontsize=8, color="#666", ha="left")
        p = out_dir / f"{a.tag}_fig{i}_{contrast}_layerwise.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
