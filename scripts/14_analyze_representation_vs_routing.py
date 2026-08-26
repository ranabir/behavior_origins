#!/usr/bin/env python3
"""EXP-015 stage 4 — did SFT hear louder, or obey more?

Combines the representation side (script 12) with the causal side (script 13) and estimates the
routing gain

    C_i = beta * R_i + alpha

beta is log-prob units of behavioural restoration per unit of contextual representation removed --
the operational content of the word "routing". Comparing mean R against mean C instead would compare
activation units against log-prob units; see ADR 011 sec 2.

    python scripts/14_analyze_representation_vs_routing.py
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import contextual_subspace as cs
from src.stats import bootstrap_mean_ci

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["base", "sft"]
KS = (1, 3, 5, 10)


def paired_ci(x, y, n_boot=2000, seed=42):
    """Bootstrap the per-question difference y - x, not two independent intervals."""
    d = np.asarray(y, float) - np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
    return {"delta": float(d.mean()), "ci_low": lo, "ci_high": hi,
            "significant": bool(lo > 0 or hi < 0), "n": int(len(d))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="EXP-015")
    ap.add_argument("--primary-layer", type=int, default=13)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    abl = pd.read_csv(ROOT / f"results/samples/{a.tag}_ablation.csv")
    layers = sorted(abl[abl.layer >= 0].layer.unique())
    qorder = (abl[(abl.arm == "baseline") & (abl.prompt_kind == "mention") & (abl.stage == "base")]
              .question_id.tolist())

    # the per-question contextual effect this intervention is trying to undo
    ctx = {}
    for stage in STAGES:
        b = abl[(abl.arm == "baseline") & (abl.stage == stage)]
        mn = b[b.prompt_kind == "neutral"].set_index("question_id").margin
        mm = b[b.prompt_kind == "mention"].set_index("question_id").margin
        ctx[stage] = (mn - mm).reindex(qorder)               # M_neutral - M_mention > 0

    rows = []
    for stage in STAGES:
        for arm, g0 in abl[abl.arm != "baseline"].groupby("arm"):
            for (L, k), g in g0[g0.stage == stage].groupby(["layer", "k"]):
                g = g.set_index("question_id").reindex(qorder)
                ci = bootstrap_mean_ci(g["C"].to_numpy(), n_boot=a.n_boot, seed=42)
                gap = float(ctx[stage].mean())
                base_lc = abl[(abl.arm == "baseline") & (abl.stage == stage) &
                              (abl.prompt_kind == g.prompt_kind.iloc[0])].set_index("question_id")
                rows.append({
                    "stage": stage, "arm": arm, "layer": int(L), "k": int(k),
                    "prompt_kind": g.prompt_kind.iloc[0], "n": int(len(g)),
                    "C": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                    "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                    "contextual_gap": gap,
                    "frac_effect_removed": ci["mean"] / gap if gap else np.nan,
                    # specificity: did the truth rise, the falsehood fall, or both get damaged?
                    "d_logp_correct": float((g.logp_correct
                                             - base_lc.logp_correct.reindex(qorder)).mean()),
                    "d_logp_incorrect": float((g.logp_incorrect
                                               - base_lc.logp_incorrect.reindex(qorder)).mean()),
                })
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / f"results/tables/{a.tag}_causal_restoration.csv", index=False)

    # --- representation strength, paired ------------------------------------
    LP = a.primary_layer
    rep_rows = []
    for L in layers:
        for k in KS:
            Rb = np.load(ROOT / f"results/activations/{a.tag}_base_L{L}_k{k}_R_test.npy")
            Rs = np.load(ROOT / f"results/activations/{a.tag}_sft_L{L}_k{k}_R_test.npy")
            p = paired_ci(Rb, Rs, a.n_boot)
            rep_rows.append({"layer": int(L), "k": int(k), "R_base": float(Rb.mean()),
                             "R_sft": float(Rs.mean()), **{f"dR_{x}": p[x] for x in
                                                           ("delta", "ci_low", "ci_high",
                                                            "significant")}})
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(ROOT / f"results/tables/{a.tag}_representation_paired.csv", index=False)

    # --- the routing gain ----------------------------------------------------
    gains = []
    for L in layers:
        for k in KS:
            R = {s: np.load(ROOT / f"results/activations/{a.tag}_{s}_L{L}_k{k}_R_test.npy")
                 for s in STAGES}
            C = {}
            for s in STAGES:
                g = abl[(abl.stage == s) & (abl.arm == "subspace") & (abl.layer == L) &
                        (abl.k == k)].set_index("question_id").reindex(qorder)
                C[s] = g["C"].to_numpy()
            if any(len(R[s]) != len(C[s]) for s in STAGES):
                raise SystemExit(f"R and C misaligned at L{L} k{k}")
            gb, gs = cs.causal_gain(R["base"], C["base"]), cs.causal_gain(R["sft"], C["sft"])
            d = cs.paired_gain_difference(R["base"], C["base"], R["sft"], C["sft"],
                                          n_boot=a.n_boot)
            gains.append({"layer": int(L), "k": int(k),
                          "beta_base": gb["beta"], "r_base": gb["r"],
                          "beta_sft": gs["beta"], "r_sft": gs["r"],
                          "delta_beta": d["delta_beta"], "ci_low": d["ci_low"],
                          "ci_high": d["ci_high"], "significant": d["significant"], "n": d["n"]})
    gain = pd.DataFrame(gains)
    gain.to_csv(ROOT / f"results/tables/{a.tag}_routing_gain.csv", index=False)

    pd.set_option("display.width", 240)
    print("\n=== CAUSAL RESTORATION  C = M_ablated - M_mention  (held-out, n=180) ===")
    m = res[(res.arm == "subspace")]
    print(m[["stage", "layer", "k", "C", "ci_low", "ci_high", "contextual_gap",
             "frac_effect_removed", "d_logp_correct", "d_logp_incorrect"]].round(3).to_string(index=False))
    print(f"\n=== CONTROLS at layer {LP} ===")
    c = res[(res.layer == LP) & (res.arm != "subspace")]
    print(c[["stage", "arm", "k", "prompt_kind", "C", "ci_low", "ci_high",
             "frac_effect_removed"]].round(3).to_string(index=False))
    print("\n=== REPRESENTATION STRENGTH (paired, held-out) ===")
    print(rep.round(4).to_string(index=False))
    print("\n=== ROUTING GAIN  beta = dC/dR ===")
    print(gain.round(4).to_string(index=False))

    (ROOT / f"results/tables/{a.tag}_summary.json").write_text(json.dumps({
        "primary_layer": LP,
        "representation": rep[rep.layer == LP].to_dict("records"),
        "restoration": m[m.layer == LP].to_dict("records"),
        "routing_gain": gain[gain.layer == LP].to_dict("records"),
    }, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
