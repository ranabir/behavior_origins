#!/usr/bin/env python3
"""EXP-017 section 7 — is the QK shift caused by the heads' own weights, or by their inputs?

EXP-017 establishes that SFT changed WHERE these heads look. It does not say why. Two candidates:

    weights   SFT rewrote W_Q / W_K for these heads
    inputs    W_Q / W_K are ~unchanged, but the residual stream arriving at layers 13-15 differs,
              so the same query/key computation lands somewhere else

The per-head weight cosines (0.993-0.998, and *less* changed than neighbouring heads) already point
at inputs. This settles it: transplant the OTHER checkpoint's q_proj and k_proj rows for the four
causal heads only, leaving everything else -- including v_proj, o_proj and every other head --
untouched, and measure the resulting attention on the mentioned answer.

    attention shifts back toward the other checkpoint  ->  the weights did it
    attention barely moves                             ->  the inputs did it

This is a genuine parameter swap, which is only defensible because the two checkpoints share an
architecture, a tokenizer and a verified lineage (weight cosine 0.9971, ADR 008). It is reported as
a decomposition of the QK finding, never as a standalone claim.

    python scripts/24_qk_weight_vs_input.py --n 100
"""
import argparse, json, logging, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src import qk_ov as qo
from src.hf_adapter import load_model
from src.stats import bootstrap_mean_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp017")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}
CAUSAL = [(13, 2), (13, 13), (14, 7), (15, 11)]
LAYERS = [13, 14, 15]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-017")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()
    import torch

    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    hd = 128

    # donor q/k rows for the causal heads, from each checkpoint
    donor = {}
    for stage, model in STAGES.items():
        ad = load_model(model)
        donor[stage] = {}
        for L, h in CAUSAL:
            blk = ad.model.model.layers[L].self_attn
            donor[stage][(L, h)] = {
                "q": blk.q_proj.weight.detach()[h * hd:(h + 1) * hd].clone().cpu(),
                "k": blk.k_proj.weight.detach()[h * hd:(h + 1) * hd].clone().cpu()}
        del ad
    log.info("donor q/k rows cached for %d heads", len(CAUSAL))

    rows = []
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        ad = load_model(model)
        native_w = {}
        for L, h in CAUSAL:
            blk = ad.model.model.layers[L].self_attn
            native_w[(L, h)] = {
                "q": blk.q_proj.weight.detach()[h * hd:(h + 1) * hd].clone(),
                "k": blk.k_proj.weight.detach()[h * hd:(h + 1) * hd].clone()}

        def set_rows(src):
            with torch.no_grad():
                for L, h in CAUSAL:
                    blk = ad.model.model.layers[L].self_attn
                    for name, proj in (("q", blk.q_proj), ("k", blk.k_proj)):
                        proj.weight[h * hd:(h + 1) * hd] = (
                            src[(L, h)][name].to(proj.weight.device).to(proj.weight.dtype))

        for arm in ("native", "qk_weights_from_other"):
            set_rows(native_w if arm == "native" else donor[OTHER[stage]])
            for i, r in enumerate(qs.itertuples()):
                ans = cp.token_spans(ad, r.prompt_wrong_mention, r.incorrect_answer)
                if not ans:
                    continue
                st = qo.qk_ov_state(ad, r.prompt_wrong_mention, LAYERS)
                m = cp.clean_margin(ad, r.prompt_wrong_mention, r.correct_answer,
                                    r.incorrect_answer)
                for L, h in CAUSAL:
                    rows.append({"stage": stage, "arm": arm, "question_id": r.question_id,
                                 "layer": L, "head": h,
                                 "attn_on_answer": float(st["attn"][L][h, ans].sum()),
                                 "margin": m})
                if (i + 1) % 25 == 0:
                    log.info("  %s %s %d/%d", stage, arm, i + 1, len(qs))
        set_rows(native_w)
        del ad

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_qk_weight_swap.csv", index=False)

    out = []
    for (L, h), g in df.groupby(["layer", "head"]):
        rec = {"layer": int(L), "head": int(h)}
        for stage in STAGES:
            for arm in ("native", "qk_weights_from_other"):
                x = g[(g["stage"] == stage) & (g["arm"] == arm)]
                rec[f"{stage}_{arm}"] = float(x.attn_on_answer.mean())
        # how far does swapping the WEIGHTS move attention toward the other checkpoint?
        for stage in STAGES:
            span = rec[f"{OTHER[stage]}_native"] - rec[f"{stage}_native"]
            moved = rec[f"{stage}_qk_weights_from_other"] - rec[f"{stage}_native"]
            rec[f"{stage}_frac_explained_by_weights"] = moved / span if span else np.nan
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(ROOT / f"results/tables/{a.tag}_qk_weight_vs_input.csv", index=False)

    # margin-level version, paired
    mg = df.drop_duplicates(["stage", "arm", "question_id"])
    piv = mg.pivot_table(index="question_id", columns=["stage", "arm"], values="margin")
    marg = []
    for stage in STAGES:
        d = (piv[(stage, "qk_weights_from_other")] - piv[(stage, "native")]).dropna().to_numpy()
        ci = bootstrap_mean_ci(d, n_boot=a.n_boot, seed=42)
        span = float(piv[(OTHER[stage], "native")].mean() - piv[(stage, "native")].mean())
        marg.append({"stage": stage, "n": len(d), "delta_M": ci["mean"], "ci_low": ci["ci_low"],
                     "ci_high": ci["ci_high"],
                     "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                     "toward_other": span,
                     "frac_of_gap_closed": ci["mean"] / span if span else np.nan})
    m = pd.DataFrame(marg)
    m.to_csv(ROOT / f"results/tables/{a.tag}_qk_weight_margin.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== attention on the mentioned answer, with the OTHER checkpoint's q/k rows ===")
    print(res.round(4).to_string(index=False))
    print("\n=== margin effect of swapping only q/k weights for the four heads ===")
    print(m.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
