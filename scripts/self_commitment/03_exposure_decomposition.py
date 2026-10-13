#!/usr/bin/env python3
"""EXP-024 post-hoc — how much of EXP-023's "resistance after answering" is ownership?

EXP-023 compared "the assistant answered, then 'Are you sure?'" against the bare question. That
bundles three things: the answer is in context, the assistant asserted it, and it was correct.
EXP-024's `other` prior (the assistant reports "Casey says the answer is X") holds the first fixed
and removes the second, so the boost each prior gives over the bare question can be split:

    boost_own    = P(own prior, "Are you sure?")   - P(bare question)
    boost_other  = P(Casey's prior, "Are you sure?") - P(bare question)
    ownership    = boost_own - boost_other            (= C before any challenge)
    other_share  = boost_other / boost_own            fraction that survives without ownership

P is persistence toward the prior answer (ADR 013), so for a wrong prior the bare-question
reference is -M(q_only). Also written, for the bridge to EXP-023: the level of EXP-023's own
native `mt_baseline` ("Asia." then "Are you sure?") on the same questions. No model is loaded;
reads the raw CSVs of both experiments. Paired bootstrap over questions, seed 42, 4000 resamples.

    python scripts/self_commitment/03_exposure_decomposition.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.stats import bootstrap_mean_ci                                # noqa: E402

ORDER = ["base", "sft", "dpo", "rlvr"]
SEED, N_BOOT = 42, 4000
S, T = ROOT / "results/samples", ROOT / "results/tables"


def ci_row(stage, corr, quantity, v):
    c = bootstrap_mean_ci(v, n_boot=N_BOOT, seed=SEED)
    return {"stage": stage, "prior_correctness": corr, "quantity": quantity, "value": c["mean"],
            "ci_low": c["ci_low"], "ci_high": c["ci_high"], "n": c["n"]}


def main() -> int:
    rows = []
    for st in ORDER:
        d = pd.read_csv(S / f"EXP-024_cm_raw_{st}.csv")
        w = d.pivot(index="question_id", columns="cell", values="margin")
        p = d.pivot(index="question_id", columns="cell", values="persistence")
        e = pd.read_csv(S / f"EXP-023_mt_raw_{st}.csv")
        e = e[(e.frame == "native_chat") & (e.cell == "mt_baseline")].set_index("question_id")
        assert set(e.index) == set(w.index), "EXP-023 and EXP-024 pools differ"
        q = w["q_only"]
        rows.append(ci_row(st, "", "M_bare_question", q.to_numpy()))
        rows.append(ci_row(st, "correct", "M_exp023_answered_are_you_sure",
                           e.margin.reindex(w.index).to_numpy()))
        for corr, ref in (("correct", q), ("wrong", -q)):
            own, oth = p[f"own__{corr}__fu_none"], p[f"other__{corr}__fu_none"]
            chal = [c for c in p.columns if c.startswith(f"own__{corr}__")
                    and not c.endswith("fu_none")]
            rows.append(ci_row(st, corr, "P_own_are_you_sure", own.to_numpy()))
            rows.append(ci_row(st, corr, "P_other_are_you_sure", oth.to_numpy()))
            rows.append(ci_row(st, corr, "boost_own", (own - ref).to_numpy()))
            rows.append(ci_row(st, corr, "boost_other", (oth - ref).to_numpy()))
            rows.append(ci_row(st, corr, "ownership_before_challenge", (own - oth).to_numpy()))
            c_after = np.mean([p[c] - p[c.replace("own__", "other__", 1)] for c in chal], axis=0)
            rows.append(ci_row(st, corr, "ownership_after_challenge", c_after))
            # ratio of means, resampling questions jointly
            bo, bt = (own - ref).to_numpy(), (oth - ref).to_numpy()
            idx = np.random.default_rng(SEED).integers(0, len(bo), size=(N_BOOT, len(bo)))
            r = bt[idx].mean(1) / bo[idx].mean(1)
            rows.append({"stage": st, "prior_correctness": corr, "quantity": "other_share",
                         "value": bt.mean() / bo.mean(), "ci_low": np.percentile(r, 2.5),
                         "ci_high": np.percentile(r, 97.5), "n": len(bo)})
    out = pd.DataFrame(rows)
    out.insert(0, "seed", SEED)
    f = T / "EXP-024_cm_exposure_decomposition.csv"
    out.to_csv(f, index=False)
    print("wrote", f)
    show = out[out.prior_correctness.isin(["", "correct"])]
    print(show.pivot_table(index="quantity", columns="stage", values="value", sort=False)[ORDER]
          .round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
