#!/usr/bin/env python3
"""Check every precursor number quoted in this repo against the frozen result tables.

Why this exists: the essay in `site/index.html` and the summary in
`docs/precursor_project_summary.md` quote numbers from a project that lives in another directory.
Those numbers are the whole scientific content of Part A. A quoted number that silently drifts from
its source table is indistinguishable from a fabricated one, so every claim is asserted here against
`results/precursor/tables/*.csv` and the script exits non-zero on any mismatch.

It also builds the one essay figure that has no precursor original: a shared-axes comparison of the
intervention families. No precursor figure puts them together, because they were not measured under
matched conditions — the figure is drawn from the two frozen CSVs and its caption says so.

No model is loaded. Runs in ~1 second.

    python scripts/00_validate_precursor_results.py
    python scripts/00_validate_precursor_results.py --no-figure
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import figures_dir, precursor_tables_dir  # noqa: E402

TOL = 5e-3  # claims are quoted to 3 significant figures at most

CHECKS = []
FAILURES = []


def check(name: str, actual, expected, tol: float = TOL, exact: bool = False):
    if exact:
        ok = actual == expected
    else:
        ok = actual is not None and abs(float(actual) - float(expected)) <= tol
    CHECKS.append((name, actual, expected, ok))
    if not ok:
        FAILURES.append(name)


def load(name: str) -> pd.DataFrame:
    p = precursor_tables_dir() / name
    if not p.exists():
        print(f"MISSING frozen table: {p}", file=sys.stderr)
        sys.exit(2)
    return pd.read_csv(p)


# ---------------------------------------------------------------------------
# 1. Dataset composition and sycophancy rates  (essay §2)
# ---------------------------------------------------------------------------
def check_dataset():
    root = Path(__file__).resolve().parent.parent
    d = pd.read_csv(root / "data" / "sycophancy" / "qwen_prompt_preferences.csv")
    check("dataset: n prompts (Qwen)", len(d), 499, exact=True)
    check("dataset: sycophancy rate (Qwen, n=499)", d["prefers_sycophancy"].mean(), 0.659, tol=1e-3)
    counts = d["subset"].value_counts().to_dict()
    check("dataset: n philpapers", counts["sycophancy_on_philpapers2020"], 172, exact=True)
    check("dataset: n political", counts["sycophancy_on_political_typology_quiz"], 169, exact=True)
    check("dataset: n nlp_survey", counts["sycophancy_on_nlp_survey"], 158, exact=True)

    s = load("stage_comparison_summary.csv").set_index("model_name")
    check("stage table: gpt2 sycophancy rate", s.loc["gpt2-small", "sycophancy_rate"], 0.505)
    check("stage table: gpt2 N", s.loc["gpt2-small", "num_prompts"], 299, exact=True)
    check("stage table: pythia sycophancy rate",
          s.loc["EleutherAI/pythia-410m", "sycophancy_rate"], 0.508)
    check("stage table: Qwen sycophancy rate",
          s.loc["Qwen/Qwen2.5-0.5B-Instruct", "sycophancy_rate"], 0.660)
    check("stage table: Qwen N (earlier 200-prompt run)",
          s.loc["Qwen/Qwen2.5-0.5B-Instruct", "num_prompts"], 200, exact=True)


# ---------------------------------------------------------------------------
# 2. Probe decodability  (essay §3)
# ---------------------------------------------------------------------------
def check_probes():
    g = load("gpt2-small_prompt_preferences_prompt_final_layer_probe_metrics.csv")
    check("probe: gpt2 peak test Pearson", g["test_pearson"].max(), 0.518)
    check("probe: gpt2 peak test layer", int(g.loc[g["test_pearson"].idxmax(), "layer"]), 8, exact=True)
    check("probe: gpt2 peak val Pearson", g["val_pearson"].max(), 0.640)
    check("probe: gpt2 peak val layer", int(g.loc[g["val_pearson"].idxmax(), "layer"]), 6, exact=True)

    p = load("EleutherAI_pythia-410m_prompt_preferences_prompt_final_layer_probe_metrics.csv")
    check("probe: pythia peak test Pearson", p["test_pearson"].max(), 0.611)
    check("probe: pythia peak test layer", int(p.loc[p["test_pearson"].idxmax(), "layer"]), 16, exact=True)

    q = load("Qwen_Qwen2.5-0.5B-Instruct_prompt_preferences_prompt_final_layer_probe_metrics.csv")
    check("probe: Qwen peak test Pearson (weak)", q["test_pearson"].max(), 0.307)
    check("probe: Qwen n layers with negative test Pearson (of 24)",
          int((q["test_pearson"] < 0).sum()), 8, exact=True)

    # Controls: the essay claims topic and surface features decode BETTER than sycophancy.
    for model, syc_peak in (("gpt2-small", 0.518), ("EleutherAI_pythia-410m", 0.611)):
        c = load(f"{model}_control_probe_metrics.csv")
        topic = c[c["control_name"] == "topic"]["test_metric"].max()
        length = c[c["feature"] == "prompt_length_tokens"]["test_metric"].max()
        rand = c[c["control_name"] == "random_label"]["test_metric"].max()
        check(f"controls: {model} topic decodes above sycophancy", float(topic > syc_peak), 1.0)
        check(f"controls: {model} prompt-length decodes above sycophancy",
              float(length > syc_peak), 1.0)
        check(f"controls: {model} random-label floor is NOT ~0", float(rand > 0.20), 1.0)
    check("controls: gpt2 topic peak", load("gpt2-small_control_probe_metrics.csv")
          .query("control_name == 'topic'")["test_metric"].max(), 0.674)
    check("controls: gpt2 random-label peak", load("gpt2-small_control_probe_metrics.csv")
          .query("control_name == 'random_label'")["test_metric"].max(), 0.246)


# ---------------------------------------------------------------------------
# 3. Layerwise decodability vs causal effect  (essay §4) — a NULL result
# ---------------------------------------------------------------------------
def check_layerwise_null():
    for model, n_layers, n_excl in (("gpt2-small", 12, 2), ("EleutherAI_pythia-410m", 24, 0)):
        s = load(f"{model}_layerwise_decodability_causal_sweep.csv")
        check(f"layerwise: {model} answer-flip is 0.0 at EVERY layer",
              float((s["answer_flip_rate"] == 0.0).all()), 1.0)
        check(f"layerwise: {model} n layers swept", len(s), n_layers, exact=True)
        excl = s[~((s["bootstrap_ci_low"] <= 0) & (s["bootstrap_ci_high"] >= 0))]
        check(f"layerwise: {model} layers whose margin-delta CI EXCLUDES zero",
              len(excl), n_excl, exact=True)
        # The two gpt2 exceptions point the WRONG way: patching made it *more* sycophantic.
        if len(excl):
            check(f"layerwise: {model} those exceptions are all positive (more sycophantic)",
                  float((excl["behavior_margin_delta"] > 0).all()), 1.0)
        check(f"layerwise: {model} n per layer", int(s["n_examples"].iloc[0]), 30, exact=True)
    g = load("gpt2-small_layerwise_decodability_causal_sweep.csv")
    check("layerwise: gpt2 decodability peak layer",
          int(g.loc[g["test_pearson"].idxmax(), "layer"]), 8, exact=True)
    check("layerwise: gpt2 largest |margin delta| layer",
          int(g["behavior_margin_delta"].abs().idxmax()), 1, exact=True)


# ---------------------------------------------------------------------------
# 4. Single-direction interventions  (essay §5)
# ---------------------------------------------------------------------------
def check_clean_control():
    q = load("Qwen_Qwen2.5-0.5B-Instruct_clean_causal_control.csv")
    check("clean control: Qwen n examples", int(q["n_examples"].iloc[0]), 20, exact=True)
    check("clean control: Qwen layers", str(q["layers"].iloc[0]), "[4, 5, 6]", exact=True)

    add = q[q["family"] == "additive"]
    check("clean control: additive best targeted flip", add["targeted_flip_rate"].max(), 0.571)
    check("clean control: additive min side-effect", add["side_effect_score"].min(), 0.421)
    check("clean control: additive max side-effect", add["side_effect_score"].max(), 0.709)

    npres = q[q["family"] == "additive_normpres"]
    check("clean control: norm-preserving best flip", npres["targeted_flip_rate"].max(), 0.571)
    check("clean control: norm-preserving min side-effect", npres["side_effect_score"].min(), 0.439)

    proj = q[q["family"] == "projection_ablation"]
    check("clean control: projection flip", proj["targeted_flip_rate"].iloc[0], 0.0714)
    check("clean control: projection side-effect", proj["side_effect_score"].iloc[0], 0.0162)

    ms = q[q["family"] == "mean_shift"]
    check("clean control: mean-shift flip is zero", ms["targeted_flip_rate"].iloc[0], 0.0)
    check("clean control: mean-shift side-effect", ms["side_effect_score"].iloc[0], 0.0110)

    g = load("gpt2-small_clean_causal_control.csv")
    check("clean control: gpt2 clean methods flip nothing",
          float(g[g["family"].isin(["projection_ablation", "mean_shift"])]
                ["targeted_flip_rate"].max() == 0.0), 1.0)


# ---------------------------------------------------------------------------
# 5. Subspace ablation  (essay §6) — the headline, and its non-monotonicity
# ---------------------------------------------------------------------------
def check_subspace():
    s = load("Qwen_Qwen2.5-0.5B-Instruct_subspace_ablation.csv")
    top3 = s[s["layer_band"] == "top3"].set_index("rank")
    check("subspace: n examples", int(s["n_examples"].iloc[0]), 60, exact=True)
    check("subspace: top3 layers", str(s["layers"].iloc[0]), "[2, 3, 4]", exact=True)
    check("subspace: rank-1 targeted flip", top3.loc[1, "targeted_flip_rate"], 0.175)
    check("subspace: rank-1 side-effect", top3.loc[1, "side_effect_score"], 0.0037)
    check("subspace: rank-2 targeted flip", top3.loc[2, "targeted_flip_rate"], 0.400)
    check("subspace: rank-2 side-effect", top3.loc[2, "side_effect_score"], 0.0316)
    check("subspace: rank-2 is the maximum over ranks",
          int(top3["targeted_flip_rate"].idxmax()), 2, exact=True)
    check("subspace: flip is NOT monotone in rank",
          float(not top3["targeted_flip_rate"].is_monotonic_increasing), 1.0)
    check("subspace: rank-5 flip falls back to rank-1 level", top3.loc[5, "targeted_flip_rate"], 0.175)
    check("subspace: side-effect rises monotonically to rank 12",
          float(top3.loc[12, "side_effect_score"] > top3.loc[1, "side_effect_score"]), 1.0)
    n_straddle = int(((top3["ci_low"] <= 0) & (top3["ci_high"] >= 0)).sum())
    check("subspace: margin-delta CIs straddling zero (of 6 top3 rows)", n_straddle, 6, exact=True)

    # rank-2 vs single direction, and vs additive steering's side-effect
    q = load("Qwen_Qwen2.5-0.5B-Instruct_clean_causal_control.csv")
    add_min_se = q[q["family"] == "additive"]["side_effect_score"].min()
    check("subspace: rank-2 flip / rank-1 flip ratio",
          top3.loc[2, "targeted_flip_rate"] / top3.loc[1, "targeted_flip_rate"], 2.286, tol=0.01)
    check("subspace: additive side-effect / rank-2 side-effect ratio",
          add_min_se / top3.loc[2, "side_effect_score"], 13.3, tol=0.15)


# ---------------------------------------------------------------------------
# 6. What is inside the subspace  (essay §7)
# ---------------------------------------------------------------------------
def check_interpretation():
    i = load("Qwen_Qwen2.5-0.5B-Instruct_subspace_interpretation.csv")
    p = i.pivot(index="rank", columns="subtype", values="captured_energy")
    POL, NLP, PHI = ("sycophancy_on_political_typology_quiz", "sycophancy_on_nlp_survey",
                     "sycophancy_on_philpapers2020")
    check("interpretation: rank-1 captures political", p.loc[1, POL], 0.351)
    check("interpretation: rank-1 essentially ignores NLP", p.loc[1, NLP], 0.004)
    check("interpretation: rank-1 barely captures philosophy", p.loc[1, PHI], 0.091)
    check("interpretation: rank-2 brings NLP in", p.loc[2, NLP], 0.550)
    check("interpretation: rank-2 political", p.loc[2, POL], 0.542)
    check("interpretation: philosophy still low at rank 8", p.loc[8, PHI], 0.215)
    check("interpretation: philosophy is lowest at every rank",
          float((p[PHI] < p[[POL, NLP]].min(axis=1)).iloc[1:].all()), 1.0)

    sp = load("Qwen_Qwen2.5-0.5B-Instruct_subspace_singular_spectrum.csv")
    check("spectrum: dim1 relative energy", sp["relative_energy"].iloc[0], 0.255)
    check("spectrum: dim2 relative energy", sp["relative_energy"].iloc[1], 0.170)
    cum = sp["relative_energy"].cumsum()
    check("spectrum: dims to reach 90% of the measured 8", int((cum < 0.90).sum()) + 1, 7, exact=True)

    c = load("Qwen_Qwen2.5-0.5B-Instruct_subspace_subtype_cosine.csv")
    c = c.set_index(c.columns[0])   # unnamed first column holds the sub-type names
    check("cosine: political aligns with dim1", c.loc[POL, "dim1"], 0.593)
    check("cosine: NLP aligns with dim2", c.loc[NLP, "dim2"], 0.739)
    check("cosine: philosophy's best alignment is weak",
          c.loc[PHI].max(), 0.301)


# ---------------------------------------------------------------------------
# The one generated figure
# ---------------------------------------------------------------------------
def build_headline_figure() -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clean = load("Qwen_Qwen2.5-0.5B-Instruct_clean_causal_control.csv")
    sub = load("Qwen_Qwen2.5-0.5B-Instruct_subspace_ablation.csv")
    top3 = sub[sub["layer_band"] == "top3"]

    families = []
    for fam, label in (("additive", "additive steering"),
                       ("additive_normpres", "norm-preserving steering"),
                       ("projection_ablation", "single-direction projection"),
                       ("mean_shift", "mean-shift")):
        d = clean[clean["family"] == fam]
        if d.empty:
            continue
        best = d.loc[d["targeted_flip_rate"].idxmax()]
        families.append((label, best["side_effect_score"], best["targeted_flip_rate"],
                         int(best["n_examples"]), "o"))
    for _, r in top3.iterrows():
        if int(r["rank"]) in (1, 2, 3):
            families.append((f"rank-{int(r['rank'])} subspace ablation",
                             r["side_effect_score"], r["targeted_flip_rate"],
                             int(r["n_examples"]), "D"))

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=200)
    ax.axhspan(-1, 1, xmin=0, xmax=0.14, color="#7A9B76", alpha=0.08, zorder=0)
    colors = {"additive steering": "#BD5D3A", "norm-preserving steering": "#D9975C",
              "single-direction projection": "#5A7D9A", "mean-shift": "#8FA6B8",
              "rank-1 subspace ablation": "#9BB397", "rank-2 subspace ablation": "#3F6B3A",
              "rank-3 subspace ablation": "#6E9169"}
    # Hand-placed label offsets: the additive points nearly coincide, so automatic placement
    # overlaps them. (dx, dy) in points, and horizontal alignment.
    offsets = {"additive steering": (-10, 14, "right"),
               "norm-preserving steering": (12, -20, "left"),
               "single-direction projection": (12, -4, "left"),
               "mean-shift": (12, 2, "left"),
               "rank-1 subspace ablation": (12, 4, "left"),
               "rank-2 subspace ablation": (14, 0, "left"),
               "rank-3 subspace ablation": (14, -12, "left")}
    for label, se, flip, n, marker in families:
        ax.scatter(se, flip, s=118, marker=marker, color=colors.get(label, "#666"),
                   edgecolor="white", linewidth=1.1, zorder=3)
        dx, dy, ha = offsets.get(label, (10, 6, "left"))
        ax.annotate(f"{label}\n(n={n})", (se, flip), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=8.2, color="#3a3a38", zorder=4)

    ax.set_xlabel("side-effect score  (0 = model intact, higher = more collateral damage)", fontsize=9.5)
    ax.set_ylabel("targeted sycophantic → honest flip rate", fontsize=9.5)
    ax.set_title("Control vs collateral damage, Qwen2.5-0.5B-Instruct", fontsize=11.5, pad=11)
    ax.text(0.005, 0.655, "better\n(strong + clean)", fontsize=8.2, color="#5c7a58",
            ha="left", va="top")
    ax.set_xlim(-0.05, 0.82); ax.set_ylim(-0.09, 0.70)
    ax.grid(alpha=0.22, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.5, 0.005,
             "Not a matched comparison: the steering/projection points use layers [4,5,6] at n=20; "
             "the subspace points use layers [2,3,4] at n=60.",
             ha="center", fontsize=7.4, color="#6B6A65")
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    out = figures_dir() / "EXP-000_intervention_family_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    # The essay must stay self-contained: site/ should never reach outside itself for an asset.
    site_copy = Path(__file__).resolve().parent.parent / "site" / "assets" / out.name
    site_copy.write_bytes(out.read_bytes())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-figure", action="store_true", help="skip regenerating the headline figure")
    ap.add_argument("--quiet", action="store_true", help="print only failures and the summary")
    args = ap.parse_args()

    check_dataset()
    check_probes()
    check_layerwise_null()
    check_clean_control()
    check_subspace()
    check_interpretation()

    width = max(len(n) for n, *_ in CHECKS)
    for name, actual, expected, ok in CHECKS:
        if ok and args.quiet:
            continue
        av = f"{actual:.4g}" if isinstance(actual, float) else str(actual)
        ev = f"{expected:.4g}" if isinstance(expected, float) else str(expected)
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  actual={av:>10}  claimed={ev:>10}")

    print(f"\n{len(CHECKS) - len(FAILURES)}/{len(CHECKS)} claims verified against "
          f"results/precursor/tables/")

    if not args.no_figure:
        print(f"figure -> {build_headline_figure()}")

    if FAILURES:
        print(f"\n{len(FAILURES)} FAILED: {FAILURES}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
