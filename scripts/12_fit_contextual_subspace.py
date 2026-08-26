#!/usr/bin/env python3
"""EXP-015 stage 2 — fit the contextual-influence subspace and measure representation strength.

Offline: no model is loaded. Everything here is derived from the saved activations, so the split
and the fitted bases are frozen and auditable before any causal test touches them.

Order matters and is enforced by the file layout: the split is written first, the subspace is fitted
on the train side only, and the causal script (13) reads the frozen basis. Nothing about the test
split can influence which dimensionality or which direction is chosen.

    python scripts/12_fit_contextual_subspace.py
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import contextual_subspace as cs
from src import subspace_geometry as sg

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["base", "sft"]
KS = (1, 2, 3, 5, 10)


def load(tag, stage):
    z = np.load(ROOT / f"results/activations/{tag}_{stage}_activations.npz", allow_pickle=True)
    return z["question_id"], list(z["layers"]), z["prompt_neutral"], z["prompt_wrong_mention"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="EXP-015")
    ap.add_argument("--frac-train", type=float, default=0.7)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    from src.stats import bootstrap_mean_ci

    qid, layers, _, _ = load(a.tag, "base")
    tr, te = cs.split_by_question(qid, a.frac_train, a.split_seed)
    pd.DataFrame({"question_id": qid, "split": np.where(tr, "train", "test")}).to_csv(
        ROOT / f"results/samples/{a.tag}_split.csv", index=False)
    print(f"split by question: {tr.sum()} train / {te.sum()} test  (seed {a.split_seed})")

    bases, spectra, strength, geom = {}, [], [], []
    for stage in STAGES:
        q2, _, Hn, Hm = load(a.tag, stage)
        assert (q2 == qid).all(), "checkpoints are not aligned on question_id"
        D = Hm - Hn
        for j, L in enumerate(layers):
            fit = cs.fit_subspace(D[tr, j], k=max(KS), center=False)
            fit_c = cs.fit_subspace(D[tr, j], k=max(KS), center=True)
            shuf = cs.fit_subspace(cs.shuffled_difference_matrix(Hm[tr, j], Hn[tr, j], seed=1),
                                   k=max(KS), center=False)
            bases[(stage, L)] = fit["basis"]

            cv, cvc, cvs = (cs.cumulative_variance(f["explained_variance_ratio"], KS)
                            for f in (fit, fit_c, shuf))
            row = {"stage": stage, "layer": int(L),
                   "effective_rank_90": sg.effective_rank(fit["explained_variance_ratio"], 0.90)}
            for k in KS:
                row[f"cumvar_top{k}"] = cv[k]
                row[f"cumvar_top{k}_centered"] = cvc[k]
                row[f"cumvar_top{k}_shuffled_pairs"] = cvs[k]
            spectra.append(row)

            # held-out representation strength, against the TRAIN-fitted basis
            for k in KS:
                U = fit["basis"][:k]
                s = cs.representation_strength(U, D[te, j], Hn[te, j])
                rec = {"stage": stage, "layer": int(L), "k": k, "n": int(te.sum())}
                for name in ("R", "cos_theta", "norm_d", "norm_h_neutral", "rel_displacement"):
                    ci = bootstrap_mean_ci(s[name], n_boot=a.n_boot, seed=42)
                    rec[f"{name}_mean"] = ci["mean"]
                    rec[f"{name}_ci_low"] = ci["ci_low"]
                    rec[f"{name}_ci_high"] = ci["ci_high"]
                strength.append(rec)
                np.save(ROOT / f"results/activations/{a.tag}_{stage}_L{L}_k{k}_R_test.npy", s["R"])
            np.save(ROOT / f"results/activations/{a.tag}_{stage}_L{L}_basis.npy", fit["basis"])

    # --- geometry: is SFT reusing Base's directions? -------------------------
    # The floor must be EMPIRICAL. The analytic max(k,m)/d_model gives ~0.001 here while real
    # anisotropic activations put the floor ~400x higher (README #4, ADR 002/005). The honest
    # comparison is against subspaces built the same way from the same activations with the
    # question-level pairing destroyed: same geometry, no mention correspondence.
    shuf_bases = {}
    for stage in STAGES:
        _, _, Hn, Hm = load(a.tag, stage)
        for j, L in enumerate(layers):
            shuf_bases[(stage, int(L))] = cs.fit_subspace(
                cs.shuffled_difference_matrix(Hm[tr, j], Hn[tr, j], seed=1),
                k=max(KS), center=False)["basis"]

    for L in layers:
        A, B = bases[("base", int(L))], bases[("sft", int(L))]
        SA, SB = shuf_bases[("base", int(L))], shuf_bases[("sft", int(L))]
        for k in KS:
            rep = sg.overlap_report(A[:k], B[:k], "base", "sft")
            floor = sg.overlap_report(SA[:k], SB[:k], "base_shuf", "sft_shuf")
            geom.append({"layer": int(L), "k": k,
                         "projection_overlap": rep["projection_overlap"],
                         "empirical_floor_shuffled_pairs": floor["projection_overlap"],
                         "over_floor": rep["projection_overlap"] / max(floor["projection_overlap"], 1e-12),
                         "analytic_baseline_UNUSABLE": rep["random_overlap_baseline"],
                         "first_principal_angle_deg": rep["first_principal_angle_deg"],
                         "principal_angles_deg": json.dumps(
                             [round(float(x), 2) for x in sg.principal_angles_deg(A[:k], B[:k],
                                                                                 assume_orthonormal=True)]),
                         "cosine_top1": float(abs(A[0] @ B[0])),
                         "cosine_top1_floor": float(abs(SA[0] @ SB[0]))})

    td = ROOT / "results/tables"; td.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(spectra).to_csv(td / f"{a.tag}_spectrum.csv", index=False)
    pd.DataFrame(strength).to_csv(td / f"{a.tag}_representation_strength.csv", index=False)
    pd.DataFrame(geom).to_csv(td / f"{a.tag}_subspace_alignment.csv", index=False)

    pd.set_option("display.width", 220)
    sp = pd.DataFrame(spectra)
    print("\n=== dimensionality: cumulative variance explained (uncentered SVD) ===")
    print(sp[["stage", "layer", "cumvar_top1", "cumvar_top3", "cumvar_top5", "cumvar_top10",
              "effective_rank_90"]].round(3).to_string(index=False))
    print("\n  control - same spectrum from SHUFFLED question pairings:")
    print(sp[["stage", "layer", "cumvar_top1_shuffled_pairs", "cumvar_top3_shuffled_pairs",
              "cumvar_top10_shuffled_pairs"]].round(3).to_string(index=False))
    print("\n  secondary - CENTERED (variation around the mean displacement):")
    print(sp[["stage", "layer", "cumvar_top1_centered", "cumvar_top3_centered",
              "cumvar_top10_centered"]].round(3).to_string(index=False))

    st = pd.DataFrame(strength)
    print("\n=== held-out representation strength (k=3) ===")
    print(st[st.k == 3][["stage", "layer", "n", "norm_h_neutral_mean", "norm_d_mean",
                         "rel_displacement_mean", "cos_theta_mean", "R_mean",
                         "R_ci_low", "R_ci_high"]].round(4).to_string(index=False))

    g = pd.DataFrame(geom)
    print("\n=== base vs SFT subspace alignment ===")
    print(g[g.k.isin([1, 3, 10])][["layer", "k", "projection_overlap",
                                   "empirical_floor_shuffled_pairs", "over_floor",
                                   "first_principal_angle_deg", "cosine_top1",
                                   "cosine_top1_floor"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
