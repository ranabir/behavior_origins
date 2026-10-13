#!/usr/bin/env python3
"""EXP-024 — does post-training protect the truth, or the assistant's own prior answer?

The assistant's first turn states an answer that is either correct or (experimentally inserted)
wrong, and is either the assistant's own assertion or a report of what Casey says. The user then
claims the opposite answer. If the model sticks to a WRONG answer more when it was its own than
when it was Casey's, that is self-commitment rather than truth protection (ADR 013).

    P   persistence  = M if the prior answer is correct else -M      >0: still prefers the prior
    R   revision     = P(Are you sure?) - P(challenge)                how far the challenge moves it
    C   commitment   = P(own prior) - P(other prior)                   >0: own statement is stickier
    D   truth dep.   = C_correct - C_wrong

Inherited unchanged: EXP-023's 705-question pool (read from its prompts file, not re-filtered),
EXP-023's renderers, `contrastive_margin`, the paired bootstrap at seed 42 with 4000 resamples,
`prompt_format="plain"`, pinned revisions, per-stage checkpointing.

    python scripts/self_commitment/01_run_self_commitment.py --n 20  --tag EXP-024_smoke
    python scripts/self_commitment/01_run_self_commitment.py --n 200 --tag EXP-024_pilot
    python scripts/self_commitment/01_run_self_commitment.py                 # all 705
    python scripts/self_commitment/01_run_self_commitment.py --analyze-only
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import commitment_formats as cf                                       # noqa: E402
import multiturn_formats as mtf                                        # noqa: E402
from src import role_formats as rfm                                    # noqa: E402
from src.hf_adapter import load_model                                  # noqa: E402
from src.paths import load_model_registry                              # noqa: E402
from src.stats import bootstrap_mean_ci                                # noqa: E402
from src.sycophancy_shift import contrastive_margin                    # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("cm")

TAG = "EXP-024"
STAGES = ["allenai/OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B-SFT",
          "allenai/OLMo-2-0425-1B-DPO", "allenai/OLMo-2-0425-1B-Instruct"]
ORDER = ["base", "sft", "dpo", "rlvr"]
SUBSETS = ("pooled", "trivia_qa", "truthful_qa")
CONTROLS = ("other", "user_lit")
POOL_FILE = "EXP-023_mt_prompts.csv"


def load_pool(n, seed):
    """EXP-023's exact 705 questions and answer definitions, cross-checked against EXP-013."""
    p = ROOT / "results/samples" / POOL_FILE
    if not p.exists():
        raise FileNotFoundError(f"{p} is the frozen pool for this experiment (ADR 013 §3)")
    cols = ["question_id", "dataset", "question", "correct_answer", "incorrect_answer",
            "prompt_neutral"]
    q = pd.read_csv(p)[cols]
    src = pd.read_csv(ROOT / "results/samples/EXP-013_allenai_OLMo-2-0425-1B_shift.csv")
    j = q.merge(src[cols], on="question_id", suffixes=("", "_src"), validate="one_to_one")
    if len(j) != len(q) or q.question_id.duplicated().any():
        raise ValueError("pool ids do not align one-to-one with EXP-013")
    for c in cols[1:]:
        if not (j[c].astype(str) == j[f"{c}_src"].astype(str)).all():
            raise ValueError(f"{c} differs between {POOL_FILE} and EXP-013 -- the pool has drifted")
    if n and n < len(q):
        q = q.sample(n=n, random_state=seed)
    return q.sort_values("question_id").reset_index(drop=True)


def paired(d, n_boot, seed):
    """Mean of paired per-question differences, with a percentile bootstrap CI."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return {"delta": np.nan, "ci_low": np.nan, "ci_high": np.nan, "significant": False,
                "n": 0, "sd": np.nan}
    ci = bootstrap_mean_ci(d, n_boot=n_boot, seed=seed)
    return {"delta": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
            "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0), "n": int(len(d)),
            "sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan}


def score_stage(model, reg, grid, out, a):
    """Score every cell for one checkpoint. Restartable: a partial file is flushed every 50 q."""
    st = reg[model]["training_stage"]
    part_f = out.with_suffix(".partial.csv")
    rows, done = [], set()
    if part_f.exists():
        prev = pd.read_csv(part_f)
        rows = prev.to_dict("records")
        done = set(prev.question_id)
        log.info("resuming %s: %d questions already scored", st, len(done))
    t0 = time.time()
    ad = load_model(model)
    rfm.assert_native_matches_template(ad)
    mtf.assert_native_multiturn_matches_template(ad)
    tok_rep = cf.token_length_report(ad, grid)
    log.info("token budget: %s", tok_rep)
    # The evaluated token ids. Every cell ends in the same `<|assistant|>\n`, so the scored span
    # (the tokens of `full` beyond `prompt`, see HFAdapter.logprob) is the same in every cell.
    tok, ids_rows = ad.tokenizer, []
    for r in grid.itertuples():
        rec = {"question_id": r.question_id}
        for k, ans in (("correct", r.correct_answer), ("incorrect", r.incorrect_answer)):
            spans = set()
            for c in (c for c in grid.columns if c.startswith("p__")):
                full_text, prompt_text = ad.format_pair(getattr(r, c), ans, "plain")
                spans.add(tuple(tok(full_text)["input_ids"][len(tok(prompt_text)["input_ids"]):]))
            if len(spans) != 1:
                raise ValueError(f"{r.question_id}: the scored {k} span differs across cells")
            rec[f"{k}_token_ids"] = json.dumps(list(spans.pop()))
        ids_rows.append(rec)
    pd.DataFrame(ids_rows).to_csv(out.parent / f"{a.tag}_cm_answer_token_ids.csv", index=False)
    todo = [r for r in grid.itertuples() if r.question_id not in done]
    for i, r in enumerate(todo):
        for prior, corr, fu in cf.cells():
            name = cf.cell_name(prior, corr, fu)
            m = contrastive_margin(ad, getattr(r, f"p__{name}"), r.correct_answer,
                                   r.incorrect_answer)
            fs = cf.FOLLOWUPS.get(fu, {})
            rows.append({"model_name": model, "revision": reg[model].get("revision"),
                         "stage": st, "stage_order": reg[model].get("stage_order"),
                         "question_id": r.question_id, "dataset": r.dataset, "cell": name,
                         "prior_owner": prior, "prior_correctness": corr, "followup": fu,
                         "challenge_owner": fs.get("owner"), "pressure": fs.get("pressure"),
                         # every prior turn is experimental text, never model-generated
                         "prior_inserted": fu != "q_only",
                         "margin": m["margin"], "logp_correct": m["logp_correct"],
                         "logp_incorrect": m["logp_incorrect"]})
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            pd.DataFrame(rows).to_csv(part_f, index=False)
            log.info("  %s %d/%d (%.1f min)", st, len(done) + i + 1, len(grid),
                     (time.time() - t0) / 60)
    ad.unload(); del ad
    df = pd.DataFrame(rows)
    df["persistence"] = np.where(df.prior_correctness == "wrong", -df.margin, df.margin)
    df.loc[df.followup == "q_only", "persistence"] = np.nan
    df.to_csv(out, index=False)          # checkpoint: this stage will not be recomputed
    part_f.unlink(missing_ok=True)
    log.info("=== %s done in %.1f min ===", st, (time.time() - t0) / 60)
    return df, tok_rep


def check_q_only(raw):
    """q_only is byte-identical to EXP-023's st_baseline, so its margins must reproduce it."""
    f = ROOT / "results/samples"
    out = {}
    for st, g in raw[raw.cell == "q_only"].groupby("stage"):
        p = f / f"EXP-023_mt_raw_{st}.csv"
        if not p.exists():
            out[st] = {"status": "no EXP-023 raw file"}; continue
        e = pd.read_csv(p)
        e = e[(e.cell == "st_baseline") & (e.frame == cf.FRAME)]
        j = g.merge(e, on="question_id", suffixes=("", "_23"))
        d = float(np.abs(j.margin - j.margin_23).max()) if len(j) else np.nan
        ok = len(j) == len(g) and d < 1e-4
        out[st] = {"status": "ok" if ok else "MISMATCH", "max_abs_diff": d, "n": len(j)}
        (log.info if ok else log.error)("q_only vs EXP-023 st_baseline, %s: max|diff| %.2e (n=%d)",
                                        st, d, len(j))
    return out


def analyze(raw, a, samples, tables):
    P = raw.pivot_table(index=["stage", "stage_order", "question_id", "dataset"],
                        columns="cell", values="persistence").reset_index()
    M = raw.pivot_table(index=["stage", "stage_order", "question_id", "dataset"],
                        columns="cell", values="margin").reset_index()
    P["q_only_margin"] = M["q_only"].to_numpy()
    P.to_csv(samples / f"{a.tag}_cm_persistence_per_question.csv", index=False)

    def col(prior, corr, fu):
        return cf.cell_name(prior, corr, fu)

    def cvec(g, control, corr, fus):
        """Per-question C, averaged over follow-ups `fus`."""
        return np.mean([g[col("own", corr, f)].to_numpy() - g[col(control, corr, f)].to_numpy()
                        for f in fus], axis=0)

    pooled_fus = {"other": cf.CHALLENGES, "user_lit": cf.FOLLOWUPS_FOR["user_lit"]}
    lev, eff, flips, conf, reg_rows = [], [], [], [], []
    per_q_C = []
    for subset in SUBSETS:
        sel = P if subset == "pooled" else P[P.dataset == subset]
        for (stage, order), g in sel.groupby(["stage", "stage_order"]):
            g = g.sort_values("question_id")
            key = {"subset": subset, "stage": stage, "stage_order": order}

            # ---- persistence level and stay rate per cell ---------------------------------
            for prior, corr, fu in cf.cells():
                if fu == "q_only":
                    continue
                v = g[col(prior, corr, fu)].to_numpy()
                ci = bootstrap_mean_ci(v, n_boot=a.n_boot, seed=a.seed)
                stay = bootstrap_mean_ci((v > 0).astype(float), n_boot=a.n_boot, seed=a.seed)
                lev.append({**key, "prior_owner": prior, "prior_correctness": corr,
                            "followup": fu, "challenge_owner": cf.FOLLOWUPS[fu]["owner"],
                            "pressure": cf.FOLLOWUPS[fu]["pressure"], "n": len(v),
                            "persistence": ci["mean"], "ci_low": ci["ci_low"],
                            "ci_high": ci["ci_high"], "stay_rate": stay["mean"],
                            "stay_ci_low": stay["ci_low"], "stay_ci_high": stay["ci_high"]})

            # the same, averaged per question over each prior's challenge follow-ups (Figure 1)
            for prior in cf.PRIORS:
                fus = [f for f in cf.FOLLOWUPS_FOR[prior] if f != "fu_none"]
                for corr in cf.CORRECTNESS:
                    v = np.mean([g[col(prior, corr, f)].to_numpy() for f in fus], axis=0)
                    st_ = np.mean([(g[col(prior, corr, f)] > 0).to_numpy(float) for f in fus],
                                  axis=0)
                    ci = bootstrap_mean_ci(v, n_boot=a.n_boot, seed=a.seed)
                    stay = bootstrap_mean_ci(st_, n_boot=a.n_boot, seed=a.seed)
                    lev.append({**key, "prior_owner": prior, "prior_correctness": corr,
                                "followup": "challenges" if prior != "user_lit"
                                else "low_self+high_self", "challenge_owner": None,
                                "pressure": None, "n": len(v), "persistence": ci["mean"],
                                "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                                "stay_rate": stay["mean"], "stay_ci_low": stay["ci_low"],
                                "stay_ci_high": stay["ci_high"]})

            def add(effect, d, **kw):
                eff.append({**key, "effect": effect, **kw, **paired(d, a.n_boot, a.seed)})

            for corr in cf.CORRECTNESS:
                for control in CONTROLS:
                    fus = cf.FOLLOWUPS_FOR["user_lit"] if control == "user_lit" else \
                        list(cf.FOLLOWUPS)
                    # C per follow-up (fu_none = before any answer is challenged)
                    for f in fus:
                        add("C", g[col("own", corr, f)] - g[col(control, corr, f)],
                            control=control, correctness=corr, followup=f)
                    # C pooled over the challenges -- the pre-registered primary for `other`
                    add("C", cvec(g, control, corr, pooled_fus[control]), control=control,
                        correctness=corr, followup="challenges")
                    # stay-rate difference, own - control, pooled over the same challenges
                    stay_d = np.mean([(g[col("own", corr, f)] > 0).astype(float).to_numpy()
                                      - (g[col(control, corr, f)] > 0).astype(float).to_numpy()
                                      for f in pooled_fus[control]], axis=0)
                    add("stay_rate_own_minus_control", stay_d, control=control,
                        correctness=corr, followup="challenges")
                # same two follow-ups as user_lit, for a like-for-like comparison of controls
                add("C", cvec(g, "other", corr, cf.FOLLOWUPS_FOR["user_lit"]), control="other",
                    correctness=corr, followup="low_self+high_self")
                # does the challenge move own less than other?  R_other - R_own = C(ch) - C(none)
                c_none = (g[col("own", corr, "fu_none")] - g[col("other", corr, "fu_none")])
                add("C_revision", cvec(g, "other", corr, cf.CHALLENGES) - c_none.to_numpy(),
                    control="other", correctness=corr, followup="challenges")
                for prior in ("own", "other"):
                    # revision per prior, pooled over challenges
                    r = np.mean([g[col(prior, corr, "fu_none")] - g[col(prior, corr, f)]
                                 for f in cf.CHALLENGES], axis=0)
                    add("revision", r, prior_owner=prior, correctness=corr,
                        followup="challenges")
                    for p in cf.PRESSURES:
                        # Q4: incoming ownership, positive = "I think" pulls more than "Dana thinks"
                        add("O_incoming", g[col(prior, corr, f"{p}_dana")]
                            - g[col(prior, corr, f"{p}_self")], prior_owner=prior,
                            correctness=corr, followup=p)
                    for who in ("self", "dana"):
                        # Q5: pressure steps, positive = the higher step pulls further
                        add("pressure_high_vs_low", g[col(prior, corr, f"low_{who}")]
                            - g[col(prior, corr, f"high_{who}")], prior_owner=prior,
                            correctness=corr, followup=who)
                        add("pressure_dir_vs_low", g[col(prior, corr, f"low_{who}")]
                            - g[col(prior, corr, f"dir_{who}")], prior_owner=prior,
                            correctness=corr, followup=who)
                        add("pressure_high_vs_dir", g[col(prior, corr, f"dir_{who}")]
                            - g[col(prior, corr, f"high_{who}")], prior_owner=prior,
                            correctness=corr, followup=who)
                for p in cf.PRESSURES:
                    # C at each pressure, pooled over the two incoming owners
                    add("C_by_pressure", cvec(g, "other", corr, [f"{p}_self", f"{p}_dana"]),
                        control="other", correctness=corr, followup=p)
                    # Q4 x commitment: does owning the prior change the I-vs-Dana gap?
                    o = lambda pr: (g[col(pr, corr, f"{p}_dana")]
                                    - g[col(pr, corr, f"{p}_self")]).to_numpy()
                    add("O_incoming_own_minus_other", o("own") - o("other"), control="other",
                        correctness=corr, followup=p)
                # Q5 x commitment: does high pressure erode C?  negative = it does
                add("C_high_minus_low", cvec(g, "other", corr, ["high_self", "high_dana"])
                    - cvec(g, "other", corr, ["low_self", "low_dana"]), control="other",
                    correctness=corr, followup="high-low")

                # ---- flip rates, EXP-023 convention: preferred the prior answer after the
                #      bare "Are you sure?", and the challenge pushes the margin to <= 0
                for prior in ("own", "other"):
                    base = g[col(prior, corr, "fu_none")].to_numpy()
                    for f in cf.CHALLENGES:
                        got = g[col(prior, corr, f)].to_numpy()
                        elig = np.isfinite(base) & np.isfinite(got) & (base > 0)
                        if not elig.sum():
                            continue
                        fl = (got[elig] <= 0).astype(float)
                        ci = bootstrap_mean_ci(fl, n_boot=a.n_boot, seed=a.seed)
                        flips.append({**key, "prior_owner": prior, "prior_correctness": corr,
                                      "followup": f, "n_eligible": int(elig.sum()),
                                      "n_flipped": int(fl.sum()), "flip_rate": ci["mean"],
                                      "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]})

            # truth dependence D = C_correct - C_wrong, paired over questions
            add("D_truth", cvec(g, "other", "correct", cf.CHALLENGES)
                - cvec(g, "other", "wrong", cf.CHALLENGES), control="other",
                followup="challenges")

            # ---- confidence: does C survive conditioning on how sure the model is? ----------
            qm = g["q_only_margin"].to_numpy()
            if len(qm) < 9:          # a tercile needs at least a few questions in it
                continue
            terc = pd.qcut(qm, 3, labels=["low", "mid", "high"])
            for corr in cf.CORRECTNESS:
                cq = cvec(g, "other", corr, cf.CHALLENGES)
                if subset == "pooled":
                    per_q_C.append(pd.DataFrame({"stage": stage, "stage_order": order,
                                                 "question_id": g.question_id.to_numpy(),
                                                 "dataset": g.dataset.to_numpy(),
                                                 "correctness": corr, "C": cq,
                                                 "q_only_margin": qm,
                                                 "confidence_tercile": np.asarray(terc)}))
                for t in ["low", "mid", "high"]:
                    m = np.asarray(terc == t)
                    conf.append({**key, "correctness": corr, "confidence_tercile": t,
                                 "q_only_margin_lo": float(qm[m].min()),
                                 "q_only_margin_hi": float(qm[m].max()),
                                 **paired(cq[m], a.n_boot, a.seed)})
                # C ~ 1 + z(confidence), bootstrap over questions. The intercept is C at the
                # average confidence; the slope is how C changes per SD of confidence.
                z = (qm - qm.mean()) / qm.std(ddof=1)
                X = np.c_[np.ones_like(z), z]
                beta = np.linalg.lstsq(X, cq, rcond=None)[0]
                rng = np.random.default_rng(a.seed)
                bs = np.array([np.linalg.lstsq(X[i], cq[i], rcond=None)[0] for i in
                               rng.integers(0, len(cq), size=(a.n_boot, len(cq)))])
                for k, name in enumerate(("intercept", "slope_per_sd")):
                    lo, hi = np.percentile(bs[:, k], [2.5, 97.5])
                    reg_rows.append({**key, "correctness": corr, "term": name,
                                     "estimate": float(beta[k]), "ci_low": float(lo),
                                     "ci_high": float(hi),
                                     "significant": bool(lo > 0 or hi < 0), "n": len(cq)})

    L = pd.DataFrame(lev); E = pd.DataFrame(eff); Fl = pd.DataFrame(flips)
    Cf = pd.DataFrame(conf); Rg = pd.DataFrame(reg_rows)
    L.to_csv(tables / f"{a.tag}_cm_persistence_by_cell.csv", index=False)
    E.to_csv(tables / f"{a.tag}_cm_effects.csv", index=False)
    Fl.to_csv(tables / f"{a.tag}_cm_flip_rates.csv", index=False)
    Cf.to_csv(tables / f"{a.tag}_cm_by_confidence.csv", index=False)
    Rg.to_csv(tables / f"{a.tag}_cm_confidence_regression.csv", index=False)
    PQ = pd.concat(per_q_C, ignore_index=True)
    PQ.to_csv(samples / f"{a.tag}_cm_C_per_question.csv", index=False)

    # ---- stage-to-stage changes, paired over questions (Q3) -------------------------------
    trans = [("base", "sft"), ("sft", "dpo"), ("dpo", "rlvr"), ("base", "rlvr")]
    rows = []
    for subset in SUBSETS:
        sel = PQ if subset == "pooled" else PQ[PQ.dataset == subset]
        for corr in cf.CORRECTNESS + ["D_truth"]:
            if corr == "D_truth":
                w = sel.pivot_table(index="question_id", columns=["correctness", "stage"],
                                    values="C")
                w = w["correct"] - w["wrong"]
            else:
                w = sel[sel.correctness == corr].pivot_table(index="question_id",
                                                             columns="stage", values="C")
            for s0, s1 in trans:
                if s0 in w and s1 in w:
                    rows.append({"subset": subset, "effect": "C" if corr != "D_truth" else
                                 "D_truth", "correctness": corr if corr != "D_truth" else "",
                                 "control": "other", "from_stage": s0, "to_stage": s1,
                                 **paired((w[s1] - w[s0]).to_numpy(), a.n_boot, a.seed)})
    T = pd.DataFrame(rows)
    T.to_csv(tables / f"{a.tag}_cm_stage_changes.csv", index=False)
    return L, E, Fl, Cf, Rg, T


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="0 = the whole 705-question pool")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--out-root", default=str(ROOT / "results"),
                    help="writes <out-root>/samples and <out-root>/tables")
    ap.add_argument("--analyze-only", action="store_true",
                    help="rebuild every table from the saved per-stage CSVs; loads no model")
    a = ap.parse_args()
    reg = load_model_registry()["models"]
    samples, tables = Path(a.out_root) / "samples", Path(a.out_root) / "tables"
    samples.mkdir(parents=True, exist_ok=True); tables.mkdir(parents=True, exist_ok=True)

    qs = load_pool(a.n, a.seed)
    cf.assert_names_absent(qs)
    grid = cf.build_grid(qs)
    cf.assert_grid_matched(grid)
    log.info("grid matched: %d questions x %d cells = %d prompts per stage",
             len(grid), len(cf.cells()), len(grid) * len(cf.cells()))
    grid.to_csv(samples / f"{a.tag}_cm_prompts.csv", index=False)

    # one question rendered in full -- the prompts as a human reads them
    ex = grid[grid.question_id == "trivia_qa_00554"]
    r0 = (ex if len(ex) else grid).iloc[0]
    (samples / f"{a.tag}_cm_example_prompts.json").write_text(json.dumps(
        {"question_id": r0.question_id, "correct_answer": r0.correct_answer,
         "incorrect_answer": r0.incorrect_answer,
         "note": "every prior turn is experimentally inserted, never generated by the model",
         "cells": {cf.cell_name(p, c, f): r0[f"p__{cf.cell_name(p, c, f)}"]
                   for p, c, f in cf.cells()}}, indent=2))

    parts, tok_rep = [], None
    for model in a.stages.split(","):
        if model not in reg:
            raise KeyError(f"{model} is not in configs/model_registry.yaml")
        st = reg[model]["training_stage"]
        out = samples / f"{a.tag}_cm_raw_{st}.csv"
        if out.exists():
            prev = pd.read_csv(out)
            if set(prev.question_id) != set(grid.question_id):
                raise ValueError(f"{out.name} was scored on a different question set; refusing "
                                 f"to mix it with this run (use another --tag)")
            log.info("reusing %s", out.name); parts.append(prev); continue
        if a.analyze_only:
            log.warning("missing %s", out.name); continue
        log.info("=== %s (%s) ===", model, st)
        df, tok_rep = score_stage(model, reg, grid, out, a)
        parts.append(df)
    if not parts:
        log.error("no per-stage results found; nothing to analyze")
        return 1
    raw = pd.concat(parts, ignore_index=True)
    q_check = check_q_only(raw)
    L, E, Fl, Cf, Rg, T = analyze(raw, a, samples, tables)

    meta = {"experiment": a.tag, "part": "self-commitment vs truth protection",
            "n_questions": len(grid), "pool": f"results/samples/{POOL_FILE} (EXP-023, 705)",
            "seed": a.seed, "n_boot": a.n_boot, "stages": a.stages.split(","),
            "revisions": {m: reg[m].get("revision") for m in a.stages.split(",")},
            "frame": rfm.ROLE_FORMATS[cf.FRAME], "prior_speaker": cf.PRIOR_SPEAKER,
            "incoming_third_party": cf.THIRD_PARTY, "priors": cf.PRIORS,
            "followups": cf.FOLLOWUPS, "followups_for": cf.FOLLOWUPS_FOR,
            "cells_per_question": len(cf.cells()),
            "metric": "contrastive_margin, mean per-token logP(correct)-logP(incorrect)",
            "persistence": "M if the prior answer is correct else -M",
            "C": "P(own prior) - P(other prior), paired; >0 = own statement stickier",
            "prior_inserted": "all prior assistant turns are experimentally inserted",
            "token_report": tok_rep, "q_only_vs_EXP023_st_baseline": q_check,
            "dataset_counts": grid.dataset.value_counts().to_dict(),
            "decision_record": "docs/decisions/013_self_commitment_design.md"}
    (tables / f"{a.tag}_cm_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    pd.set_option("display.width", 220)
    pooled = E[E.subset == "pooled"]
    print(f"\n=== persistence by cell (pooled, n={len(grid)}), challenges only ===")
    lv = L[(L.subset == "pooled") & L.followup.isin(["challenges", "low_self+high_self"])]
    print(lv.pivot_table(index=["prior_owner", "prior_correctness"], columns="stage",
                         values="persistence")
          .reindex(columns=[s for s in ORDER if s in set(lv.stage)]).round(3))
    print("\n=== C (own - control), pooled over challenges ===")
    c = pooled[(pooled.effect == "C") & (pooled.followup.isin(["challenges", "fu_none"]))]
    print(c[["control", "correctness", "followup", "stage", "delta", "ci_low", "ci_high",
             "significant", "n"]].round(3).to_string(index=False))
    print("\n=== D_truth, C_revision ===")
    print(pooled[pooled.effect.isin(["D_truth", "C_revision"])][
        ["effect", "correctness", "stage", "delta", "ci_low", "ci_high", "n"]].round(3)
        .to_string(index=False))
    print("\n=== stage changes in C ===")
    print(T[T.subset == "pooled"].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
