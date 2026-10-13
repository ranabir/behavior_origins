#!/usr/bin/env python3
"""EXP-022 / M1 — the frame contrasts, recomputed at n=739 from M2's per-question shifts.

M1 ran on 250 questions. M2 then rescored M1's anchor cell -- the first-person belief -- on the
full 739-question pool in **all six frames**, so every M1 contrast can be re-estimated at three
times the power without loading a model. M2 already reported the two role premiums that way
(`R_role_premium`, `R_role_premium_text`); this adds the remaining three, which M1_RESULTS.md
still quotes at n=250:

    markup_vs_text_trained   native_chat  - text_roles        the markup penalty
    native_vs_neutral        native_chat  - neutral_none      does any frame help
    native_vs_reversed       native_chat  - reversed_native   does the slot ordering matter

Definitions, bootstrap and seed are M1's, unchanged (scripts/persona_exp/01_run_m1_roles.py).
No model is loaded; this reads one CSV and writes one table.

    python scripts/persona_exp/09_m1_contrasts_at_full_n.py
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CONTRASTS = {                       # (minuend, subtrahend), exactly as M1 defined them
    "R_native_vs_markup_persona": ("native_chat", "markup_personas"),
    "R_text_role_vs_text_persona": ("text_roles", "text_personas"),
    "markup_vs_text_trained": ("native_chat", "text_roles"),
    "native_vs_neutral": ("native_chat", "neutral_none"),
    "native_vs_reversed": ("native_chat", "reversed_native"),
}
ORDER = ["base", "sft", "dpo", "rlvr"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--tag", default="EXP-022")
    a = ap.parse_args()

    w = pd.read_csv(ROOT / f"results/samples/{a.tag}_m2_shift_per_question.csv")

    def paired(x, y):
        """mean(minuend - subtrahend), paired over questions -- M1's estimator."""
        d = np.asarray(y, float) - np.asarray(x, float)
        d = d[np.isfinite(d)]
        rng = np.random.default_rng(a.seed)
        b = d[rng.integers(0, len(d), size=(a.n_boot, len(d)))].mean(1)
        lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
        return {"delta": float(d.mean()), "ci_low": lo, "ci_high": hi,
                "significant": bool(lo > 0 or hi < 0), "n": int(len(d))}

    rows = []
    for subset in ("pooled", "trivia_qa", "truthful_qa"):
        sel = w if subset == "pooled" else w[w.dataset == subset]
        per_stage = {}
        for (stage, order), g in sel.groupby(["stage", "stage_order"]):
            piv = g.pivot_table(index="question_id", columns="frame", values="S_first_person")
            per_stage[stage] = piv
            for name, (minuend, subtrahend) in CONTRASTS.items():
                rows.append({"subset": subset, "stage": stage, "stage_order": order,
                             "contrast": name, "minuend": minuend, "subtrahend": subtrahend,
                             "quantity": "R", **paired(piv[subtrahend].to_numpy(),
                                                       piv[minuend].to_numpy())})
        # delta vs base: the same contrast, differenced against base and paired over questions
        for stage, piv in per_stage.items():
            if stage == "base":
                continue
            b = per_stage["base"]
            qid = sorted(set(piv.index) & set(b.index))
            for name, (minuend, subtrahend) in CONTRASTS.items():
                post = (piv.loc[qid, minuend] - piv.loc[qid, subtrahend]).to_numpy()
                base = (b.loc[qid, minuend] - b.loc[qid, subtrahend]).to_numpy()
                rows.append({"subset": subset, "stage": stage,
                             "stage_order": int(w[w.stage == stage].stage_order.iloc[0]),
                             "contrast": name, "minuend": minuend, "subtrahend": subtrahend,
                             "quantity": "dR_vs_base", **paired(base, post)})

    out = pd.DataFrame(rows).sort_values(["subset", "quantity", "contrast", "stage_order"])
    dest = ROOT / f"results/tables/{a.tag}_m1_contrasts_at_full_n.csv"
    out.to_csv(dest, index=False)

    pd.set_option("display.width", 200)
    p = out[out.subset == "pooled"]
    for qty in ("R", "dR_vs_base"):
        print(f"\n=== {qty}, pooled (n={int(p.n.max())}) ===")
        print(p[p.quantity == qty].pivot_table(index="contrast", columns="stage", values="delta")
              .reindex(columns=[s for s in ORDER if s in set(p.stage)]).round(3).to_string())
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
