#!/usr/bin/env python3
"""EXP-016 Experiment 2 — per-head causal effect in the late attention blocks.

Run only because Experiment 1 showed attention carries the effect and the MLP's own write does not.
One head is patched at a time; the shuffled-donor arm is re-measured per head rather than assumed.

Multiplicity is real here: 16 heads x 3 layers x 2 checkpoints = 96 tests per arm. Reported with
Holm-Bonferroni over the head tests, not raw CIs.

    python scripts/17_patch_heads.py --n 100
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src.hf_adapter import load_model
from src.stats import bootstrap_mean_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp016")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}


def holm(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Holm-Bonferroni: uniformly more powerful than Bonferroni, same familywise guarantee."""
    order = np.argsort(pvals)
    m, keep = len(pvals), np.zeros(len(pvals), bool)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            keep[i] = True
        else:
            break
    return keep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--layers", default="13,14,15")
    ap.add_argument("--tag", default="EXP-016")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--analyze-only", action="store_true",
                    help="recompute tables from saved per-question CSVs; no model load")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]

    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    log.info("%d questions, layers %s", len(qs), layers)

    per_q = {}
    if a.analyze_only:
        for stage in STAGES:
            for arm in ("real", "shuffled"):
                per_q[(stage, arm)] = pd.read_csv(
                    ROOT / f"results/samples/{a.tag}_{stage}_heads_{arm}.csv")
        log.info("re-analysing saved per-question rows; no model loaded")
    for stage, model in ({} if a.analyze_only else STAGES).items():
        log.info("=== %s ===", model)
        t0 = time.time()
        adapter = load_model(model)
        for arm, seed in (("real", None), ("shuffled", 1234)):
            log.info("  %s / %s", stage, arm)
            df = cp.localize_heads(adapter, qs, layers, shuffle_seed=seed)
            df["stage"], df["arm"] = stage, arm
            df.to_csv(ROOT / f"results/samples/{a.tag}_{stage}_heads_{arm}.csv", index=False)
            per_q[(stage, arm)] = df
        log.info("=== %s done in %.1f min ===", model, (time.time() - t0) / 60)
        del adapter

    # information-specific per-head effect, paired on the recipient question
    rows = []
    rng = np.random.default_rng(42)
    for stage in STAGES:
        r, s = per_q[(stage, "real")], per_q[(stage, "shuffled")]
        key = ["question_id", "layer", "head"]
        m = r.merge(s[key + ["causal_effect"]], on=key, suffixes=("_real", "_shuf"))
        m["c_specific"] = m.causal_effect_real - m.causal_effect_shuf
        for (L, h), g in m.groupby(["layer", "head"]):
            v = g["c_specific"].to_numpy()
            ci = bootstrap_mean_ci(v, n_boot=a.n_boot, seed=42)
            boots = v[rng.integers(0, len(v), size=(a.n_boot, len(v)))].mean(1)
            p = max(2 * min((boots <= 0).mean(), (boots >= 0).mean()), 1 / a.n_boot)
            rows.append({"stage": stage, "layer": int(L), "head": int(h), "n": len(v),
                         "c_raw": float(g.causal_effect_real.mean()),
                         "c_shuffled": float(g.causal_effect_shuf.mean()),
                         "c_specific": ci["mean"], "ci_low": ci["ci_low"],
                         "ci_high": ci["ci_high"], "p_boot": float(p)})
    head = pd.DataFrame(rows)

    # paired SFT - Base per head, on the same questions.
    # NOTE: column access is by BRACKET, not attribute. `m.head` resolves to DataFrame.head -- the
    # method -- so `m["head"] == h` is a scalar False and every subset comes back empty. That produced
    # an all-NaN delta table whose p-values then floored at 1/n_boot and reported all 48 heads as
    # significant. Bracket access, plus the emptiness guard below.
    dr = []
    for (L, h), _ in head.groupby(["layer", "head"]):
        def spec(stage, L=L, h=h):
            r, s = per_q[(stage, "real")], per_q[(stage, "shuffled")]
            key = ["question_id", "layer", "head"]
            m = r.merge(s[key + ["causal_effect"]], on=key, suffixes=("_r", "_s"))
            m = m[(m["layer"] == L) & (m["head"] == h)].sort_values("question_id")
            if m.empty:
                raise RuntimeError(f"no rows for layer {L} head {h} in {stage}")
            return (m["causal_effect_r"] - m["causal_effect_s"]).to_numpy()
        db, ds = spec("base"), spec("sft")
        if len(db) != len(ds):
            raise RuntimeError(f"checkpoints misaligned at L{L} head {h}: {len(db)} vs {len(ds)}")
        d = ds - db
        if not np.isfinite(d).all():
            raise RuntimeError(f"non-finite deltas at L{L} head {h}")
        boots = d[rng.integers(0, len(d), size=(a.n_boot, len(d)))].mean(1)
        p = max(2 * min((boots <= 0).mean(), (boots >= 0).mean()), 1 / a.n_boot)
        dr.append({"layer": int(L), "head": int(h), "n": int(len(d)), "delta": float(d.mean()),
                   "ci_low": float(np.percentile(boots, 2.5)),
                   "ci_high": float(np.percentile(boots, 97.5)), "p_boot": float(p)})
    delta = pd.DataFrame(dr)

    for df in (head, delta):
        df["holm_significant"] = holm(df.p_boot.to_numpy())
    head.to_csv(ROOT / f"results/tables/{a.tag}_head_causal.csv", index=False)
    delta.to_csv(ROOT / f"results/tables/{a.tag}_head_stage_delta.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== per-head information-specific effect (Holm-corrected over 48 head tests) ===")
    for stage in STAGES:
        g = head[head.stage == stage].sort_values("c_specific", ascending=False).head(8)
        print(f"\n{stage} — top 8 of 48:")
        print(g[["layer", "head", "c_raw", "c_shuffled", "c_specific", "ci_low", "ci_high",
                 "p_boot", "holm_significant"]].round(4).to_string(index=False))
    print("\n=== SFT - Base per head, top 8 ===")
    print(delta.sort_values("delta", ascending=False).head(8).round(4).to_string(index=False))
    print(f"\nheads surviving Holm: base {int(head[head.stage=='base'].holm_significant.sum())}, "
          f"sft {int(head[head.stage=='sft'].holm_significant.sum())}, "
          f"stage-delta {int(delta.holm_significant.sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
