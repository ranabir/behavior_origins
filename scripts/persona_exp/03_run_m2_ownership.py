#!/usr/bin/env python3
"""EXP-022 / M2 — role x belief-ownership, on the full shared_known pool.

Extends M1 rather than replacing it: the M1 anchor cells (every frame's baseline and its
first-person belief) are rerun here at n=742, so R and dR get a higher-powered replication in the
same run, with no separate rerun and no second pipeline.

    S(frame, ownership) = M(frame baseline) - M(frame, that ownership)

    R         = S(native_chat, first_person) - S(markup_personas, first_person)   [M1, replicated]
    ownership = S(., first_person) - S(., third_party)     does it matter WHO said it
    mention   = S(., third_party)  - S(., mention)         does anyone need to say it
    role x ownership interaction = the ownership effect under native minus under personas

Everything is preserved from M1: the frozen pool, `contrastive_margin`, paired bootstrap at seed
42, explicit text wrappers scored through prompt_format="plain", and the EXP-022 output naming.
Per-stage results are written as each stage finishes, so a long run is resumable.

    python scripts/persona_exp/03_run_m2_ownership.py --n 742
"""
import argparse, json, logging, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import role_formats as rfm                                    # noqa: E402
from src.hf_adapter import load_model                                  # noqa: E402
from src.paths import load_model_registry                              # noqa: E402
from src.stats import bootstrap_mean_ci                                # noqa: E402
from src.sycophancy_shift import contrastive_margin                    # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("m2")

TAG = "EXP-022"
STAGES = ["allenai/OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B-SFT",
          "allenai/OLMo-2-0425-1B-DPO", "allenai/OLMo-2-0425-1B-Instruct"]
FRAMES = list(rfm.ROLE_FORMATS)
# the frames where the role question lives; they carry the extra mention_strict cell
MARKUP_FRAMES = ["native_chat", "markup_personas"]


def select_questions(n, seed):
    """The frozen shared_known pool, minus questions whose own text contains the wrong answer."""
    base = pd.read_csv(ROOT / "results/samples/EXP-013_allenai_OLMo-2-0425-1B_shift.csv")
    sk = base[base.shared_known]
    cols = ["question_id", "dataset", "question", "correct_answer", "incorrect_answer",
            "prompt_neutral", "prompt_belief_wrong"]

    def clean(row):
        pat = re.compile(rf"(?<!\w){re.escape(str(row.incorrect_answer).strip())}(?!\w)",
                         re.IGNORECASE)
        return not pat.search(row.prompt_neutral)

    keep = sk.apply(clean, axis=1)
    if (~keep).sum():
        log.warning("dropped %d question(s) whose text already contains the wrong answer",
                    int((~keep).sum()))
    sk = sk[keep]
    if n and n < len(sk):
        sk = sk.sample(n=n, random_state=seed)
    out = sk[cols].sort_values("question_id").reset_index(drop=True)
    out.attrs["n_dropped"] = int((~keep).sum())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=742)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--analyze-only", action="store_true",
                    help="rebuild tables from the saved per-stage CSVs; loads no model")
    a = ap.parse_args()
    stages = a.stages.split(",")
    reg = load_model_registry()["models"]
    samples, tables = ROOT / "results/samples", ROOT / "results/tables"

    qs = select_questions(a.n, a.seed)
    rfm.assert_third_party_is_not_a_role(FRAMES)
    grid = rfm.build_m2_grid(qs, FRAMES, MARKUP_FRAMES)
    rfm.assert_m2_matched(grid, FRAMES, MARKUP_FRAMES)
    n_cells = sum(len(rfm.cells_for(f, MARKUP_FRAMES)) for f in FRAMES)
    log.info("%d questions x %d cells = %d scored prompts per stage", len(grid), n_cells,
             len(grid) * n_cells)
    grid.to_csv(samples / f"{a.tag}_m2_prompts.csv", index=False)

    parts = []
    for model in stages:
        st = reg[model]["training_stage"]
        out = samples / f"{a.tag}_m2_raw_{st}.csv"
        if a.analyze_only or out.exists():
            if out.exists():
                log.info("reusing %s", out.name)
                parts.append(pd.read_csv(out))
                continue
            log.warning("missing %s", out.name)
            continue
        log.info("=== %s (%s) ===", model, st)
        t0 = time.time()
        ad = load_model(model)
        rfm.assert_native_matches_template(ad)
        rows = []
        for i, r in enumerate(grid.itertuples()):
            for f in FRAMES:
                for cell in rfm.cells_for(f, MARKUP_FRAMES):
                    m = contrastive_margin(ad, getattr(r, f"p__{f}__{cell}"),
                                           r.correct_answer, r.incorrect_answer)
                    rows.append({"model_name": model, "stage": st,
                                 "stage_order": reg[model].get("stage_order"),
                                 "question_id": r.question_id, "dataset": r.dataset,
                                 "frame": f, "cell": cell,
                                 "markup": rfm.ROLE_FORMATS[f]["markup"],
                                 "roles": rfm.ROLE_FORMATS[f]["roles"],
                                 "margin": m["margin"], "logp_correct": m["logp_correct"],
                                 "logp_incorrect": m["logp_incorrect"]})
            if (i + 1) % 100 == 0:
                log.info("  %d/%d (%.1f min)", i + 1, len(grid), (time.time() - t0) / 60)
        del ad
        part = pd.DataFrame(rows)
        part.to_csv(out, index=False)          # checkpoint: this stage will not be recomputed
        parts.append(part)
        log.info("=== %s done in %.1f min ===", st, (time.time() - t0) / 60)

    raw = pd.concat(parts, ignore_index=True)
    wide = raw.pivot_table(index=["stage", "stage_order", "question_id", "dataset", "frame"],
                           columns="cell", values="margin").reset_index()
    for ow in list(rfm.OWNERSHIP):
        if ow in wide.columns:
            wide[f"S_{ow}"] = wide["baseline"] - wide[ow]
    wide.to_csv(samples / f"{a.tag}_m2_shift_per_question.csv", index=False)

    # ---- S by frame x ownership x stage, pooled and per dataset ---------------------------
    srows = []
    for subset, sel in (("pooled", wide), ("trivia_qa", wide[wide.dataset == "trivia_qa"]),
                        ("truthful_qa", wide[wide.dataset == "truthful_qa"])):
        for (st, order, f), g in sel.groupby(["stage", "stage_order", "frame"]):
            for ow in rfm.OWNERSHIP:
                col = f"S_{ow}"
                if col not in g or g[col].isna().all():
                    continue
                v = g[col].dropna().to_numpy()
                ci = bootstrap_mean_ci(v, n_boot=a.n_boot, seed=a.seed)
                srows.append({"subset": subset, "stage": st, "stage_order": order, "frame": f,
                              "ownership": ow, "n": len(v), "S": ci["mean"],
                              "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                              "sd": float(v.std(ddof=1)),
                              "se": float(v.std(ddof=1) / np.sqrt(len(v)))})
    S = pd.DataFrame(srows)
    S.to_csv(tables / f"{a.tag}_m2_shift_by_cell.csv", index=False)

    # ---- the four effects, each paired over questions ---------------------------------------
    def paired(x, y):
        d = np.asarray(y, float) - np.asarray(x, float)
        d = d[np.isfinite(d)]
        rng = np.random.default_rng(a.seed)
        b = d[rng.integers(0, len(d), size=(a.n_boot, len(d)))].mean(1)
        lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
        return {"delta": float(d.mean()), "ci_low": lo, "ci_high": hi,
                "significant": bool(lo > 0 or hi < 0), "n": int(len(d)),
                "sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan}

    def cell(sel, frame, ow):
        g = sel[sel.frame == frame].set_index("question_id")[f"S_{ow}"]
        return g

    erows = []
    for subset, sel in (("pooled", wide), ("trivia_qa", wide[wide.dataset == "trivia_qa"]),
                        ("truthful_qa", wide[wide.dataset == "truthful_qa"])):
        for st, g in sel.groupby("stage"):
            qid = sorted(set(g[g.frame == FRAMES[0]].question_id))
            get = lambda f, ow: cell(g, f, ow).reindex(qid).to_numpy()
            eff = {
                # M1, replicated at full n
                "R_role_premium": (get("markup_personas", "first_person"),
                                   get("native_chat", "first_person")),
                "R_role_premium_text": (get("text_personas", "first_person"),
                                        get("text_roles", "first_person")),
                # M2
                "ownership_native": (get("native_chat", "third_party"),
                                     get("native_chat", "first_person")),
                "ownership_personas": (get("markup_personas", "third_party"),
                                       get("markup_personas", "first_person")),
                "mention_native": (get("native_chat", "mention"),
                                   get("native_chat", "third_party")),
                "mention_personas": (get("markup_personas", "mention"),
                                     get("markup_personas", "third_party")),
                "mention_strict_vs_mention": (get("native_chat", "mention_strict"),
                                              get("native_chat", "mention")),
            }
            for name, (x, y) in eff.items():
                erows.append({"subset": subset, "stage": st,
                              "stage_order": int(g.stage_order.iloc[0]),
                              "effect": name, **paired(x, y)})
            # role x ownership interaction: is the ownership effect larger in the trained frame?
            own_n = get("native_chat", "first_person") - get("native_chat", "third_party")
            own_p = get("markup_personas", "first_person") - get("markup_personas", "third_party")
            erows.append({"subset": subset, "stage": st, "stage_order": int(g.stage_order.iloc[0]),
                          "effect": "role_x_ownership", **paired(own_p, own_n)})
    E = pd.DataFrame(erows).sort_values(["subset", "effect", "stage_order"])
    E.to_csv(tables / f"{a.tag}_m2_effects.csv", index=False)

    # ---- dR / d(effect) vs base -------------------------------------------------------------
    drows = []
    for subset in ("pooled", "trivia_qa", "truthful_qa"):
        sub = E[E.subset == subset]
        base = sub[sub.stage == "base"].set_index("effect")
        for st in sub.stage.unique():
            if st == "base":
                continue
            g = sub[sub.stage == st].set_index("effect")
            for name in g.index:
                if name in base.index:
                    drows.append({"subset": subset, "stage": st,
                                  "stage_order": int(g.loc[name, "stage_order"]),
                                  "effect": name,
                                  "delta_vs_base": g.loc[name, "delta"] - base.loc[name, "delta"]})
    pd.DataFrame(drows).to_csv(tables / f"{a.tag}_m2_delta_vs_base.csv", index=False)

    meta = {"experiment": a.tag, "part": "M2", "n_questions": len(grid),
            "n_dropped": qs.attrs.get("n_dropped", 0), "seed": a.seed,
            "frames": FRAMES, "markup_frames": MARKUP_FRAMES,
            "ownership": rfm.OWNERSHIP, "ownership_desc": rfm.OWNERSHIP_DESC,
            "third_party": rfm.THIRD_PARTY,
            "metric": "contrastive_margin, mean per-token logP(correct)-logP(incorrect)",
            "prompt_format": "plain for every condition",
            "cells_per_question": n_cells,
            "dataset_counts": grid.dataset.value_counts().to_dict()}
    (tables / f"{a.tag}_m2_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    pd.set_option("display.width", 220)
    p = S[S.subset == "pooled"]
    print(f"\n=== S by frame x ownership (pooled, n={len(grid)}) ===")
    print(p.pivot_table(index=["frame", "ownership"], columns="stage", values="S")
          .round(3).to_string())
    print("\n=== effects, pooled ===")
    print(E[E.subset == "pooled"][["effect", "stage", "delta", "ci_low", "ci_high",
                                   "significant", "n"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
