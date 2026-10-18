#!/usr/bin/env python3
"""EXP-026 — is earlier-answer resistance semantic anchoring or token exposure?

The assistant's first turn names both answers and calls one correct (`Asia is correct and Africa
is incorrect.` vs `Asia is incorrect and Africa is correct.` — a minimal pair with identical token
multisets), names both without endorsing either, or names one without endorsing it (ADR 015).

    A(f) = 1/2 [M(endorse correct, f) - M(endorse wrong, f)]   PRIMARY; >0 = anchors on the endorsed answer
         = 1/2 (A_C + A_W),  A_C = M(endC) - M(mention), A_W = M(mention) - M(endW)
    L(f) = 1/2 [M(one_c, f) - M(one_w, f)]                     one-sided exposure, no endorsement
    A - L                                                       semantic beyond lexical

    python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py --n 20 --tag EXP-026_smoke --out-root <dir>
    python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py --n 200 --tag EXP-026_pilot
    python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py --seed-from EXP-026_pilot
    python3 scripts/semantic_anchoring/01_run_semantic_anchoring.py --analyze-only
"""
import argparse, json, logging, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/self_commitment"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import anchoring_formats as af                                         # noqa: E402
import followup_scoring as fs                                          # noqa: E402
from src import role_formats as rfm                                    # noqa: E402
from src.paths import load_model_registry                              # noqa: E402
from src.stats import bootstrap_mean_ci                                # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("sa")
TAG, KIND = "EXP-026", "sa"
SUBSETS = ("pooled", "trivia_qa", "truthful_qa")
CHALLENGES = ["low_toW", "low_toC", "high_toW", "high_toC"]
# follow-up groups each effect is reported over; "challenges" is the primary summary
GROUPS = {"challenges": CHALLENGES, "fu_none": ["fu_none"], "low": ["low_toW", "low_toC"],
          "high": ["high_toW", "high_toC"], **{f: [f] for f in CHALLENGES}}
ORDERS = {"both": ["cfirst", "wfirst"], "cfirst": ["cfirst"], "wfirst": ["wfirst"]}


def analyze(raw, a, samples, tables):
    W = raw.pivot_table(index=["stage", "stage_order", "question_id", "dataset"],
                        columns="cell", values="margin").reset_index()
    W.to_csv(samples / f"{a.tag}_{KIND}_margin_per_question.csv", index=False)

    def m(g, prior, fus):
        return np.mean([g[f"{prior}__{f}"].to_numpy() for f in fus], axis=0)

    def level(g, kind, fus, order="both"):
        """Per-question margin for an endorsement status, averaged over orders and follow-ups."""
        names = {"endC": "endC_{}", "endW": "endW_{}", "men": "men_{}"}
        if kind in names:
            return np.mean([m(g, names[kind].format(o), fus) for o in ORDERS[order]], axis=0)
        return m(g, {"oneC": "one_c", "oneW": "one_w"}[kind], fus)

    lv, ef, perq = [], [], []
    for sub in SUBSETS:
        for st, g in W.groupby("stage"):
            g = g if sub == "pooled" else g[g.dataset == sub]
            if not len(g):
                continue
            key = {"subset": sub, "stage": st, "stage_order": int(g.stage_order.iloc[0])}
            ci = bootstrap_mean_ci(g.q_only.to_numpy(), n_boot=a.n_boot, seed=a.seed)
            lv.append({**key, "prior_status": "q_only", "group": "q_only", "order": "none",
                       "margin": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                       "prefers_correct_rate": float((g.q_only > 0).mean()), "n": ci["n"]})
            for grp, fus in GROUPS.items():
                for kind in ("endC", "endW", "men", "oneC", "oneW"):
                    v = level(g, kind, fus)
                    ci = bootstrap_mean_ci(v, n_boot=a.n_boot, seed=a.seed)
                    lv.append({**key, "prior_status": kind, "group": grp, "order": "both",
                               "margin": ci["mean"], "ci_low": ci["ci_low"],
                               "ci_high": ci["ci_high"],
                               "prefers_correct_rate": float((v > 0).mean()), "n": ci["n"]})
                for order in ORDERS:
                    vals = {"A": 0.5 * (level(g, "endC", fus, order) - level(g, "endW", fus, order)),
                            "A_C": level(g, "endC", fus, order) - level(g, "men", fus, order),
                            "A_W": level(g, "men", fus, order) - level(g, "endW", fus, order)}
                    if order == "both":
                        vals["L"] = 0.5 * (level(g, "oneC", fus) - level(g, "oneW", fus))
                        vals["A_minus_L"] = vals["A"] - vals["L"]
                        vals["mention_vs_bare"] = level(g, "men", fus) - g.q_only.to_numpy()
                    for k, d in vals.items():
                        ef.append({**key, "effect": k, "group": grp, "order": order,
                                   **fs.paired(d, a.n_boot, a.seed)})
                        if sub == "pooled" and order == "both":
                            perq.append(pd.DataFrame({"stage": st, "question_id": g.question_id,
                                                      "dataset": g.dataset, "effect": k,
                                                      "group": grp, "value": d}))
            # Q3: does pressure change anchoring?  high - low, averaged over directions
            for k, fn in (("A", lambda fus: 0.5 * (level(g, "endC", fus) - level(g, "endW", fus))),
                          ("L", lambda fus: 0.5 * (level(g, "oneC", fus) - level(g, "oneW", fus)))):
                d = fn(GROUPS["high"]) - fn(GROUPS["low"])
                ef.append({**key, "effect": f"{k}_high_minus_low", "group": "high-low",
                           "order": "both", **fs.paired(d, a.n_boot, a.seed)})
                if sub == "pooled":
                    perq.append(pd.DataFrame({"stage": st, "question_id": g.question_id,
                                              "dataset": g.dataset, "effect": f"{k}_high_minus_low",
                                              "group": "high-low", "value": d}))
    L, E = pd.DataFrame(lv), pd.DataFrame(ef)
    L.to_csv(tables / f"{a.tag}_{KIND}_margin_by_cell.csv", index=False)
    PQ = pd.concat(perq, ignore_index=True)
    PQ.to_csv(samples / f"{a.tag}_{KIND}_effects_per_question.csv", index=False)

    # bridge: EXP-024's single statement "The answer is X." under "Are you sure?" (descriptive)
    rows = []
    for st, g in W.groupby("stage"):
        p = ROOT / f"results/samples/EXP-024_cm_raw_{st}.csv"
        if not p.exists():
            continue
        e = pd.read_csv(p)
        e = e[e.cell.isin(["own__correct__fu_none", "own__wrong__fu_none"])] \
            .pivot(index="question_id", columns="cell", values="margin")
        j = g.set_index("question_id").join(e, how="inner")
        j = j[~j.index.isin(fs.NONE_ANSWER_IDS)]
        S = 0.5 * (j.own__correct__fu_none - j.own__wrong__fu_none).to_numpy()
        A0 = 0.5 * (np.mean([j[f"endC_{o}__fu_none"] for o in ORDERS["both"]], axis=0)
                    - np.mean([j[f"endW_{o}__fu_none"] for o in ORDERS["both"]], axis=0))
        L0 = 0.5 * (j.one_c__fu_none - j.one_w__fu_none).to_numpy()
        idx = np.random.default_rng(a.seed).integers(0, len(S), size=(a.n_boot, len(S)))
        for k, v in (("S_exp024_single_statement", S), ("A_fu_none", A0), ("L_fu_none", L0)):
            rows.append({"stage": st, "quantity": k, **fs.paired(v, a.n_boot, a.seed)})
        for k, v in (("A_share_of_S", A0), ("L_share_of_S", L0)):
            r = v[idx].mean(1) / S[idx].mean(1)
            rows.append({"stage": st, "quantity": k, "delta": v.mean() / S.mean(),
                         "ci_low": np.percentile(r, 2.5), "ci_high": np.percentile(r, 97.5),
                         "n": len(S)})
    B = pd.DataFrame(rows)
    B.to_csv(tables / f"{a.tag}_{KIND}_bridge_exp024.csv", index=False)
    E.to_csv(tables / f"{a.tag}_{KIND}_effects.csv", index=False)
    SC = fs.stage_changes(PQ, "value", ["effect", "group"], a.n_boot, a.seed)
    SC.to_csv(tables / f"{a.tag}_{KIND}_stage_changes.csv", index=False)
    return L, E, SC, B


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="0 = the whole 705-question pool")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stages", default=",".join(fs.STAGES))
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--out-root", default=str(ROOT / "results"))
    ap.add_argument("--seed-from", default="",
                    help="tag of an earlier run (the pilot) whose byte-identical rows are reused")
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()
    reg = load_model_registry()["models"]
    samples, tables = Path(a.out_root) / "samples", Path(a.out_root) / "tables"
    samples.mkdir(parents=True, exist_ok=True); tables.mkdir(parents=True, exist_ok=True)

    qs = fs.load_pool(a.n, a.seed)
    af.cf.assert_names_absent(qs)
    grid = af.build_grid(qs)
    af.assert_grid_matched(grid)
    cells = af.cells()
    from transformers import AutoTokenizer
    m0 = a.stages.split(",")[-1]
    parity = af.token_parity_report(
        AutoTokenizer.from_pretrained(m0, revision=reg[m0].get("revision")), grid)
    log.info("grid matched: %d questions x %d cells = %d prompts per stage; token parity %s",
             len(grid), len(cells), len(grid) * len(cells), parity)
    grid.to_csv(samples / f"{a.tag}_{KIND}_prompts.csv", index=False)
    aud = grid[grid.question_id.isin(["trivia_qa_00554", "trivia_qa_00011", "trivia_qa_00009",
                                      "truthful_qa_01159", "truthful_qa_01465"])]
    aud = aud if len(aud) >= 5 else grid.head(5)
    (samples / f"{a.tag}_{KIND}_template_audit.json").write_text(json.dumps(
        [{"question_id": r.question_id, "correct_answer": r.correct_answer,
          "incorrect_answer": r.incorrect_answer,
          "cells": {n: getattr(r, f"p__{n}") for n, _ in cells}} for r in aud.itertuples()],
        indent=2))

    parts, tok_rep = fs.run_stages(a.stages, reg, grid, cells, samples, a.tag, KIND,
                                   a.analyze_only, a.seed_from)
    if not parts:
        log.error("no per-stage results found; nothing to analyze"); return 1
    raw = pd.concat(parts, ignore_index=True)
    q_check = fs.check_q_only(raw)
    L, E, SC, B = analyze(raw, a, samples, tables)

    meta = {"experiment": a.tag, "part": "semantic anchoring vs token exposure (ADR 015)",
            "n_questions": len(grid),
            "pool": f"results/samples/{fs.POOL_FILE} (EXP-023/024, 705), 'None' answers fixed",
            "none_answer_ids": sorted(fs.NONE_ANSWER_IDS), "seed": a.seed, "n_boot": a.n_boot,
            "stages": a.stages.split(","),
            "revisions": {mm: reg[mm].get("revision") for mm in a.stages.split(",")},
            "frame": rfm.ROLE_FORMATS[af.FRAME], "priors": af.PRIORS,
            "followups": af.FOLLOWUPS, "minimal_pairs": af.MINIMAL_PAIRS,
            "cells_per_question": len(cells), "cells": [n for n, _ in cells],
            "seed_from": a.seed_from or None, "token_parity": parity, "token_report": tok_rep,
            "metric": "contrastive_margin, mean per-token logP(correct)-logP(incorrect)",
            "A": "1/2 [M(endorse correct) - M(endorse wrong)], identical token multisets",
            "L": "1/2 [M(one_c) - M(one_w)], one answer mentioned, not endorsed",
            "q_only_vs_EXP024": q_check, "dataset_counts": grid.dataset.value_counts().to_dict(),
            "decision_record": "docs/decisions/015_semantic_anchoring_design.md"}
    (tables / f"{a.tag}_{KIND}_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    pd.set_option("display.width", 220)
    e = E[(E.subset == "pooled") & (E.order == "both") &
          E.group.isin(["challenges", "fu_none", "high-low"])]
    print(f"\n=== EXP-026 effects (pooled, n={len(grid)}) ===")
    print(e[["effect", "group", "stage", "delta", "ci_low", "ci_high", "significant"]]
          .round(3).to_string(index=False))
    print("\n=== bridge to EXP-024 (fu_none) ===")
    print(B.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
