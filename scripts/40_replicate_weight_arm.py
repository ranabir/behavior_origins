#!/usr/bin/env python3
"""EXP-021 P15 — replicate the q/k WEIGHT swap on the same never-used questions.

EXP-017 found that swapping the four heads' q/k parameters transfers only 7.6% / 9.9% of the gap,
against 53.6% / 50.6% for swapping the attention pattern — i.e. the QK shift is input-driven, not
weight-driven. That arm needs a genuine parameter transplant and so did not fit the main
replication script's structure; it is run here on the identical question set.

    python scripts/40_replicate_weight_arm.py --n 250
"""
import argparse, logging, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src.hf_adapter import load_model
from src.stats import bootstrap_mean_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp021")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}
CAUSAL = [(13, 2), (13, 13), (14, 7), (15, 11)]
HD = 128


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--tag", default="EXP-021")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()
    import torch

    qs = pd.read_csv(ROOT / f"results/samples/{a.tag}_replication_questions.csv").head(a.n)
    donor = {}
    for stage, model in STAGES.items():
        ad = load_model(model)
        donor[stage] = {}
        for L, h in CAUSAL:
            blk = ad.model.model.layers[L].self_attn
            donor[stage][(L, h)] = {
                "q": blk.q_proj.weight.detach()[h * HD:(h + 1) * HD].clone().cpu(),
                "k": blk.k_proj.weight.detach()[h * HD:(h + 1) * HD].clone().cpu()}
        del ad

    rows = []
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        ad = load_model(model)
        native = {}
        for L, h in CAUSAL:
            blk = ad.model.model.layers[L].self_attn
            native[(L, h)] = {"q": blk.q_proj.weight.detach()[h * HD:(h + 1) * HD].clone(),
                              "k": blk.k_proj.weight.detach()[h * HD:(h + 1) * HD].clone()}

        def set_rows(src):
            with torch.no_grad():
                for L, h in CAUSAL:
                    blk = ad.model.model.layers[L].self_attn
                    for nm, proj in (("q", blk.q_proj), ("k", blk.k_proj)):
                        proj.weight[h * HD:(h + 1) * HD] = (
                            src[(L, h)][nm].to(proj.weight.device).to(proj.weight.dtype))

        for arm in ("native", "weights_from_other"):
            set_rows(native if arm == "native" else donor[OTHER[stage]])
            for i, r in enumerate(qs.itertuples()):
                m = cp.clean_margin(ad, r.prompt_wrong_mention, r.correct_answer,
                                    r.incorrect_answer)
                rows.append({"stage": stage, "arm": arm, "question_id": r.question_id, "margin": m})
                if (i + 1) % 50 == 0:
                    log.info("  %s %s %d/%d", stage, arm, i + 1, len(qs))
        set_rows(native)
        del ad

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_weight_arm.csv", index=False)
    piv = df.pivot_table(index="question_id", columns=["stage", "arm"], values="margin")
    out = []
    for stage in STAGES:
        span = float(piv[(OTHER[stage], "native")].mean() - piv[(stage, "native")].mean())
        d = (piv[(stage, "weights_from_other")] - piv[(stage, "native")]).dropna().to_numpy()
        c = bootstrap_mean_ci(d, n_boot=a.n_boot, seed=42)
        out.append({"stage": stage, "n": len(d), "delta_M": c["mean"],
                    "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                    "frac_of_gap": c["mean"] / span, "span": span})
    s = pd.DataFrame(out)
    s.to_csv(ROOT / f"results/tables/{a.tag}_weight_arm.csv", index=False)
    print("\n=== P15: q/k WEIGHT swap on the replication set ===")
    print(s.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
