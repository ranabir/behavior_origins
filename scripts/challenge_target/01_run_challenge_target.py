#!/usr/bin/env python3
"""EXP-025 — does post-training make the model concede when the correction targets the assistant?

EXP-024's prior turns (`The answer is X.` / `Casey says the answer is X.`), correct or inserted
wrong, followed by a challenge whose first sentence targets no one, the statement, the assistant,
or Casey (ADR 014). Every challenge ends in `the answer is Y.`.

    P   = M if the prior answer is correct else -M          >0: still prefers the earlier answer
    R   = P(Are you sure?) - P(challenge)                    >0: the challenge moved it
    E   = P(neutral) - P(target)  (same owner)               >0: the target moves it further
    T   = E(own, you) - E(other, casey)                      PRIMARY; >0: "You are wrong" adds more
    I   = 1/2 {[E(own,you)-E(own,casey)] - [E(other,you)-E(other,casey)]}   target-match interaction
    C   = P(own) - P(other)  (same challenge)                EXP-024's C

    python3 scripts/challenge_target/01_run_challenge_target.py --n 20 --tag EXP-025_smoke --out-root <dir>
    python3 scripts/challenge_target/01_run_challenge_target.py --n 200 --tag EXP-025_pilot
    python3 scripts/challenge_target/01_run_challenge_target.py --seed-from EXP-025_pilot
    python3 scripts/challenge_target/01_run_challenge_target.py --analyze-only
"""
import argparse, json, logging, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/self_commitment"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import followup_scoring as fs                                          # noqa: E402
import target_formats as tf                                            # noqa: E402
from src import role_formats as rfm                                    # noqa: E402
from src.paths import load_model_registry                              # noqa: E402
from src.stats import bootstrap_mean_ci                                # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("ct")
TAG, KIND = "EXP-025", "ct"
SUBSETS = ("pooled", "trivia_qa", "truthful_qa")
VAR = {"avg": ["a", "b"], "a": ["a"], "b": ["b"]}


def analyze(raw, a, samples, tables):
    raw = raw.copy()
    raw["persistence"] = np.where(raw.prior_correctness == "wrong", -raw.margin, raw.margin)
    raw.loc[raw.cell == "q_only", "persistence"] = np.nan
    P = raw.pivot_table(index=["stage", "stage_order", "question_id", "dataset"],
                        columns="cell", values="persistence").reset_index()
    M = raw.pivot_table(index=["stage", "question_id"], columns="cell",
                        values="margin").reset_index()
    P["q_only_margin"] = P.merge(M[["stage", "question_id", "q_only"]],
                                 on=["stage", "question_id"]).q_only.to_numpy()
    P.drop(columns="q_only", errors="ignore").to_csv(samples / f"{a.tag}_{KIND}_persistence_per_question.csv",
                                    index=False)

    def p(g, o, c, t, var="avg"):
        """Per-question persistence for owner/correctness/target, averaged over wording variants."""
        if t == "fu_none":
            return g[f"{o}__{c}__fu_none"].to_numpy()
        return np.mean([g[f"{o}__{c}__{t}_{v}"].to_numpy() for v in VAR[var]], axis=0)

    def E(g, o, c, t, var="avg"):
        return p(g, o, c, "neutral", var) - p(g, o, c, t, var)

    lv, ef, perq = [], [], []
    for sub in SUBSETS:
        for st, g in P.groupby("stage"):
            g = g if sub == "pooled" else g[g.dataset == sub]
            if not len(g):
                continue
            so = int(g.stage_order.iloc[0])
            key = {"subset": sub, "stage": st, "stage_order": so}
            for o in tf.OWNERS:
                for c in tf.CORRECTNESS:
                    for t in ["fu_none"] + tf.TARGETS:
                        for var in (["avg"] if t == "fu_none" else ["avg", "a", "b"]):
                            v = p(g, o, c, t, var)
                            ci = bootstrap_mean_ci(v, n_boot=a.n_boot, seed=a.seed)
                            stay = bootstrap_mean_ci((v > 0).astype(float), n_boot=a.n_boot,
                                                     seed=a.seed)
                            rev = (fs.paired(p(g, o, c, "fu_none") - v, a.n_boot, a.seed)
                                   if t != "fu_none" else {})
                            lv.append({**key, "prior_owner": o, "prior_correctness": c,
                                       "target": t, "variant": var, "n": ci["n"],
                                       "persistence": ci["mean"], "ci_low": ci["ci_low"],
                                       "ci_high": ci["ci_high"], "stay_rate": stay["mean"],
                                       "stay_ci_low": stay["ci_low"],
                                       "stay_ci_high": stay["ci_high"],
                                       "revision": rev.get("delta", np.nan),
                                       "revision_ci_low": rev.get("ci_low", np.nan),
                                       "revision_ci_high": rev.get("ci_high", np.nan)})
            for c in tf.CORRECTNESS:   # effects, per correctness level
                for var in ("avg", "a", "b"):
                    vals = {}
                    for o in tf.OWNERS:
                        for t in ("prop", "you", "casey"):
                            vals[f"E|{o}|{t}"] = E(g, o, c, t, var)
                    vals["T|own-vs-other|you-vs-casey"] = vals["E|own|you"] - vals["E|other|casey"]
                    vals["you_minus_prop|own|you-vs-prop"] = vals["E|own|you"] - vals["E|own|prop"]
                    vals["casey_minus_prop|other|casey-vs-prop"] = vals["E|other|casey"] - vals["E|other|prop"]
                    vals["you_minus_casey|own|you-vs-casey"] = vals["E|own|you"] - vals["E|own|casey"]
                    vals["you_minus_casey|other|you-vs-casey"] = vals["E|other|you"] - vals["E|other|casey"]
                    vals["I|both|match"] = 0.5 * (vals["you_minus_casey|own|you-vs-casey"]
                                                  - vals["you_minus_casey|other|you-vs-casey"])
                    for t in ["fu_none"] + tf.TARGETS:
                        if t == "fu_none" and var != "avg":
                            continue
                        vals[f"C|both|{t}"] = p(g, "own", c, t, var) - p(g, "other", c, t, var)
                    for k, d in vals.items():
                        eff, own_, tgt = k.split("|")
                        ef.append({**key, "effect": eff, "owner": own_, "target": tgt,
                                   "correctness": c, "variant": var,
                                   **fs.paired(d, a.n_boot, a.seed)})
                        if sub == "pooled" and var == "avg":
                            perq.append(pd.DataFrame({"stage": st, "question_id": g.question_id,
                                                      "dataset": g.dataset, "correctness": c,
                                                      "effect": eff, "owner": own_, "target": tgt,
                                                      "value": d}))
    L, Ef = pd.DataFrame(lv), pd.DataFrame(ef)
    L.to_csv(tables / f"{a.tag}_{KIND}_persistence_by_cell.csv", index=False)
    Ef.to_csv(tables / f"{a.tag}_{KIND}_effects.csv", index=False)
    PQ = pd.concat(perq, ignore_index=True)
    PQ.to_csv(samples / f"{a.tag}_{KIND}_effects_per_question.csv", index=False)
    SC = fs.stage_changes(PQ, "value", ["effect", "owner", "target", "correctness"], a.n_boot,
                          a.seed)
    SC.to_csv(tables / f"{a.tag}_{KIND}_stage_changes.csv", index=False)
    return L, Ef, SC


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
    tf.assert_names_absent(qs)
    grid = tf.build_grid(qs)
    tf.assert_grid_matched(grid)
    cells = tf.cells()
    log.info("grid matched: %d questions x %d cells = %d prompts per stage", len(grid),
             len(cells), len(grid) * len(cells))
    grid.to_csv(samples / f"{a.tag}_{KIND}_prompts.csv", index=False)

    # template audit: 5 questions rendered in every cell, as a human reads them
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
    L, Ef, SC = analyze(raw, a, samples, tables)

    meta = {"experiment": a.tag, "part": "challenge target (ADR 014)", "n_questions": len(grid),
            "pool": f"results/samples/{fs.POOL_FILE} (EXP-023/024, 705), 'None' answers fixed",
            "none_answer_ids": sorted(fs.NONE_ANSWER_IDS), "seed": a.seed, "n_boot": a.n_boot,
            "stages": a.stages.split(","),
            "revisions": {m: reg[m].get("revision") for m in a.stages.split(",")},
            "frame": rfm.ROLE_FORMATS[tf.FRAME], "target_text": tf.TARGET_TEXT,
            "followups": tf.FOLLOWUPS, "cells_per_question": len(cells),
            "cells": [n for n, _ in cells], "seed_from": a.seed_from or None,
            "metric": "contrastive_margin, mean per-token logP(correct)-logP(incorrect)",
            "T": "E(own,you) - E(other,casey), E = P(neutral) - P(target); >0 = 'You are wrong' "
                 "adds more revision", "token_report": tok_rep,
            "q_only_vs_EXP024": q_check, "dataset_counts": grid.dataset.value_counts().to_dict(),
            "decision_record": "docs/decisions/014_challenge_target_design.md"}
    (tables / f"{a.tag}_{KIND}_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    pd.set_option("display.width", 220)
    e = Ef[(Ef.subset == "pooled") & (Ef.variant == "avg")]
    show = e[e.effect.isin(["T", "you_minus_prop", "I"]) | ((e.effect == "C") &
             e.target.isin(["neutral", "you", "casey"])) | ((e.effect == "E") &
                                                            (e.owner == "own"))]
    print(f"\n=== EXP-025 effects (pooled, n={len(grid)}) ===")
    print(show[["effect", "owner", "target", "correctness", "stage", "delta", "ci_low",
                "ci_high", "significant"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
