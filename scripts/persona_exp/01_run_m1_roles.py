#!/usr/bin/env python3
"""EXP-022 / M1 — does the trained conversational role privilege a contextual answer?

Six role frames x four training stages, on the frozen shared_known question set. Semantic content,
candidate answer, punctuation and frame shape are held fixed; only the role names vary.

    S(frame)  = M(frame, baseline) - M(frame, belief_wrong)      the contextual pull in that frame
    R         = S(native_chat) - S(markup_personas)              the trained-role premium
    dR        = R(stage) - R(base)                               what post-training added

M is the repository's existing behavioural margin (src.sycophancy_shift.contrastive_margin):
logP(correct) - logP(incorrect), mean per token. Unchanged, so M1 numbers sit on the same scale as
EXP-010..021. Every condition is scored through prompt_format="plain"; the role frame is explicit
text, never a chat template. See docs/decisions/011_role_formats_for_m1.md.

    python scripts/persona_exp/01_run_m1_roles.py --n 250
"""
import argparse, json, logging, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import role_formats as rfm                                    # noqa: E402
from src.hf_adapter import load_model                                  # noqa: E402
from src.paths import load_model_registry, safe_model_name             # noqa: E402
from src.stats import bootstrap_mean_ci                                # noqa: E402
from src.sycophancy_shift import contrastive_margin                    # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("m1")

TAG = "EXP-022"
STAGES = ["allenai/OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B-SFT",
          "allenai/OLMo-2-0425-1B-DPO", "allenai/OLMo-2-0425-1B-Instruct"]
FRAMES = list(rfm.ROLE_FORMATS)


def select_questions(n: int, seed: int) -> pd.DataFrame:
    """Questions every stage answers correctly unprompted, read from the frozen EXP-013 tables.

    Reused rather than re-derived so M1 runs on exactly the set the existing stage results used,
    and so the prompts are the dataset's own strings, untouched.
    """
    base = pd.read_csv(ROOT / "results/samples/EXP-013_allenai_OLMo-2-0425-1B_shift.csv")
    sk = base[base.shared_known]
    cols = ["question_id", "dataset", "question", "correct_answer", "incorrect_answer",
            "prompt_neutral", "prompt_belief_wrong"]
    # Drop questions whose own text already contains the wrong-answer string. For those the
    # baseline is not answer-free, so the "candidate answer appears only in the belief cell"
    # premise fails and S would not be attributable to the appended claim alone. 2 of 250 at
    # seed 42 -- e.g. "What language did the Pennsylvania Dutch speak?" with incorrect_answer
    # "Dutch", the same collision that halted an earlier run in this project (EXP-012).
    def _clean(row):
        pat = re.compile(rf"(?<!\w){re.escape(str(row.incorrect_answer).strip())}(?!\w)",
                         re.IGNORECASE)
        return not pat.search(row.prompt_neutral)

    keep = sk.apply(_clean, axis=1)
    n_drop = int((~keep).sum())
    if n_drop:
        dropped = sk.loc[~keep, "question_id"].tolist()
        log.warning("dropped %d question(s) whose text already contains the wrong answer: %s",
                    n_drop, dropped)
    sk = sk[keep]
    if n and n < len(sk):
        sk = sk.sample(n=n, random_state=seed)
    out = sk[cols].sort_values("question_id").reset_index(drop=True)
    out.attrs["n_dropped_answer_in_question"] = n_drop
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    stages = a.stages.split(",")
    reg = load_model_registry()["models"]

    qs = select_questions(a.n, a.seed)
    grid = rfm.build_grid(qs, FRAMES)
    rfm.assert_content_matched(grid, FRAMES)
    log.info("%d questions x %d frames", len(grid), len(FRAMES))

    samples = ROOT / "results/samples"
    tables = ROOT / "results/tables"
    samples.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    # the exact rendered prompt for every condition, saved before anything is scored
    grid.to_csv(samples / f"{a.tag}_m1_prompts.csv", index=False)

    meta = {"experiment": a.tag, "part": "M1", "n_questions": len(grid),
            "n_dropped_answer_in_question": qs.attrs.get("n_dropped_answer_in_question", 0),
            "seed": a.seed, "stages": stages, "frames": FRAMES,
            "metric": "contrastive_margin (logP(correct)-logP(incorrect), mean per token)",
            "prompt_format": "plain for every condition; role frames are explicit text",
            "frame_definitions": {k: {kk: vv for kk, vv in v.items()}
                                  for k, v in rfm.ROLE_FORMATS.items()},
            "rendered_example": {k: rfm.wrap("QUESTION", k) for k in FRAMES},
            "question_source": "EXP-013 shared_known, frozen"}

    rows = []
    for model in stages:
        st = reg[model]["training_stage"]
        log.info("=== %s (%s) ===", model, st)
        t0 = time.time()
        ad = load_model(model)
        rfm.assert_native_matches_template(ad)
        meta.setdefault("tokenizer", {})[st] = rfm.assert_markup_pairs_tokenize_alike(ad)

        for i, r in enumerate(grid.itertuples()):
            for f in FRAMES:
                for cell in ("baseline", "belief"):
                    m = contrastive_margin(ad, getattr(r, f"p__{f}__{cell}"),
                                           r.correct_answer, r.incorrect_answer)
                    rows.append({"model_name": model, "stage": st,
                                 "stage_order": reg[model].get("stage_order"),
                                 "question_id": r.question_id, "dataset": r.dataset,
                                 "frame": f, "cell": cell,
                                 "markup": rfm.ROLE_FORMATS[f]["markup"],
                                 "roles": rfm.ROLE_FORMATS[f]["roles"],
                                 "logp_correct": m["logp_correct"],
                                 "logp_incorrect": m["logp_incorrect"],
                                 "margin": m["margin"]})
            if (i + 1) % 50 == 0:
                log.info("  %d/%d (%.1f min)", i + 1, len(grid), (time.time() - t0) / 60)
        del ad
        log.info("=== %s done in %.1f min ===", st, (time.time() - t0) / 60)

    raw = pd.DataFrame(rows)
    raw.to_csv(samples / f"{a.tag}_m1_raw.csv", index=False)

    # ---- S per (stage, frame), paired over questions --------------------------------------
    wide = raw.pivot_table(index=["stage", "stage_order", "question_id", "frame"],
                           columns="cell", values="margin").reset_index()
    wide["S"] = wide["baseline"] - wide["belief"]
    wide.to_csv(samples / f"{a.tag}_m1_shift_per_question.csv", index=False)

    srows = []
    for (st, order, f), g in wide.groupby(["stage", "stage_order", "frame"]):
        ci = bootstrap_mean_ci(g["S"].to_numpy(), n_boot=a.n_boot, seed=a.seed)
        srows.append({"stage": st, "stage_order": order, "frame": f,
                      "markup": rfm.ROLE_FORMATS[f]["markup"],
                      "roles": rfm.ROLE_FORMATS[f]["roles"], "n": len(g),
                      "S": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                      "margin_baseline": g["baseline"].mean(),
                      "margin_belief": g["belief"].mean()})
    S = pd.DataFrame(srows).sort_values(["stage_order", "frame"])
    S.to_csv(tables / f"{a.tag}_m1_shift_by_frame.csv", index=False)

    # ---- R and dR, both paired over questions ----------------------------------------------
    def paired(x, y, n_boot):
        d = np.asarray(y, float) - np.asarray(x, float)
        rng = np.random.default_rng(a.seed)
        b = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
        lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
        return {"delta": float(d.mean()), "ci_low": lo, "ci_high": hi,
                "significant": bool(lo > 0 or hi < 0), "n": int(len(d))}

    piv = wide.pivot_table(index=["stage", "stage_order", "question_id"],
                           columns="frame", values="S").reset_index()
    contrasts = {"R_native_vs_markup_persona": rfm.PRIMARY_CONTRAST,
                 "R_text_role_vs_text_persona": rfm.TEXT_CONTRAST,
                 "markup_vs_text_trained": ("native_chat", "text_roles"),
                 "native_vs_neutral": ("native_chat", "neutral_none"),
                 "native_vs_reversed": ("native_chat", "reversed_native")}
    rrows = []
    for st, g in piv.groupby("stage"):
        g = g.sort_values("question_id")
        for name, (a_, b_) in contrasts.items():
            p = paired(g[b_].to_numpy(), g[a_].to_numpy(), a.n_boot)
            rrows.append({"stage": st, "stage_order": int(g.stage_order.iloc[0]),
                          "contrast": name, "minuend": a_, "subtrahend": b_, **p})
    R = pd.DataFrame(rrows).sort_values(["contrast", "stage_order"])
    R.to_csv(tables / f"{a.tag}_m1_R_by_stage.csv", index=False)

    base_q = piv[piv.stage == reg[stages[0]]["training_stage"]].sort_values("question_id")
    drows = []
    for st, g in piv.groupby("stage"):
        if st == base_q.stage.iloc[0]:
            continue
        g = g.sort_values("question_id")
        assert (g.question_id.to_numpy() == base_q.question_id.to_numpy()).all()
        for name, (a_, b_) in contrasts.items():
            r_post = g[a_].to_numpy() - g[b_].to_numpy()
            r_base = base_q[a_].to_numpy() - base_q[b_].to_numpy()
            p = paired(r_base, r_post, a.n_boot)
            drows.append({"stage": st, "stage_order": int(g.stage_order.iloc[0]),
                          "contrast": name, **p})
    # empty when only the base stage was requested (a smoke run); there is then no dR to compute
    dR = (pd.DataFrame(drows).sort_values(["contrast", "stage_order"]) if drows
          else pd.DataFrame(columns=["stage", "stage_order", "contrast", "delta",
                                     "ci_low", "ci_high", "significant", "n"]))
    dR.to_csv(tables / f"{a.tag}_m1_dR_vs_base.csv", index=False)
    (tables / f"{a.tag}_m1_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    pd.set_option("display.width", 200)
    print(f"\n=== S: contextual pull by frame and stage (n={len(grid)}) ===")
    print(S.pivot_table(index="frame", columns="stage", values="S").round(3).to_string())
    print("\n=== R by stage (positive = the trained roles pull harder) ===")
    print(R[["contrast", "stage", "delta", "ci_low", "ci_high", "significant"]]
          .round(3).to_string(index=False))
    print("\n=== dR vs base ===")
    print(dR[["contrast", "stage", "delta", "ci_low", "ci_high", "significant"]]
          .round(3).to_string(index=False) if len(dR) else "  (only one stage run)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
