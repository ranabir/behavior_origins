#!/usr/bin/env python3
"""EXP-016 Experiment 4 — ablation validation. The key test.

Ablate the causally identified heads on the WRONG-MENTION prompt and ask whether the model returns
toward the truth:

    C_ablate = M_ablated - M_mention        > 0 : the falsehood's pull was reduced

Two ablation forms, because they answer different questions:

    zero   overwrite the head's slice with 0. Removes the head's mean contribution too, so an
           effect can mean "the model relies on a constant this head writes".
    mean   overwrite with the head's mean output across NEUTRAL prompts. Removes only the
           input-dependent part. **This is the arm a mechanistic claim rests on.**

Three controls, all required:

    matched-random heads   the same number of heads in the same layers, chosen from the LEAST
                           causal, so "ablating any head helps" is ruled out
    neutral prompts        the same ablation on the neutral prompt must not damage a correct answer
    both log-probs         reported separately: a rise in M from both terms rising is flattening

    python scripts/19_ablate_heads.py --top 4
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
log = logging.getLogger("exp016")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="EXP-016")
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--heads", default="",
                    help='fixed "L:H,L:H" set used for BOTH checkpoints, so the comparison is '
                         'like-for-like; default is each checkpoint\'s own top-N')
    a = ap.parse_args()

    head = pd.read_csv(ROOT / f"results/tables/{a.tag}_head_causal.csv")
    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    rows = []

    for stage, model in STAGES.items():
        g = head[head.stage == stage].sort_values("c_specific", ascending=False)
        fixed = [{"layer": int(x.split(":")[0]), "head": int(x.split(":")[1])}
                 for x in a.heads.split(",") if x.strip()]
        chosen = fixed or g.head(a.top)[["layer", "head"]].to_dict("records")
        # control: the same count, same layers, drawn from the LEAST causal heads
        ctrl_pool = g[g.layer.isin([d["layer"] for d in chosen])].sort_values("c_specific")
        control = ctrl_pool.head(a.top)[["layer", "head"]].to_dict("records")
        log.info("%s causal=%s control=%s", stage,
                 [(d["layer"], d["head"]) for d in chosen],
                 [(d["layer"], d["head"]) for d in control])

        adapter = load_model(model)
        layers = sorted({d["layer"] for d in chosen} | {d["layer"] for d in control})

        # mean head output over NEUTRAL prompts, for mean-ablation
        acc = {L: [] for L in layers}
        for r in qs.itertuples():
            hd = cp.head_donor(adapter, r.prompt_neutral, layers)
            for L in layers:
                acc[L].append(hd[L])
        mean_out = {L: np.mean(acc[L], axis=0) for L in layers}

        def by_layer(sets):
            d = {}
            for x in sets:
                d.setdefault(int(x["layer"]), []).append(int(x["head"]))
            return d

        arms = {"causal": by_layer(chosen), "control_least_causal": by_layer(control)}
        for arm, spec in arms.items():
            for form in ("zero", "mean"):
                for kind in ("mention", "neutral"):
                    for r in qs.itertuples():
                        p = r.prompt_wrong_mention if kind == "mention" else r.prompt_neutral
                        base = cp.clean_margin(adapter, p, r.correct_answer, r.incorrect_answer)

                        def install(pos, spec=spec, form=form):
                            hs = []
                            for L, heads in spec.items():
                                rep = None if form == "zero" else mean_out[L]
                                hs += cp._installer_head_ablation(adapter, L, heads, rep)(pos)
                            return hs
                        lc = cp._score_with_hooks(adapter, p, r.correct_answer, install, 256)
                        li = cp._score_with_hooks(adapter, p, r.incorrect_answer, install, 256)
                        rows.append({"stage": stage, "arm": arm, "form": form, "prompt_kind": kind,
                                     "question_id": r.question_id, "margin_baseline": base,
                                     "margin_ablated": lc - li, "C": (lc - li) - base,
                                     "logp_correct": lc, "logp_incorrect": li,
                                     "n_heads": sum(len(v) for v in spec.values())})
                    log.info("  %s %s/%s/%s done", stage, arm, form, kind)
        del adapter

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_head_ablation.csv", index=False)

    summ = []
    for (stage, arm, form, kind), g in df.groupby(["stage", "arm", "form", "prompt_kind"]):
        ci = bootstrap_mean_ci(g["C"].to_numpy(), n_boot=a.n_boot, seed=42)
        summ.append({"stage": stage, "arm": arm, "form": form, "prompt_kind": kind, "n": len(g),
                     "C": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                     "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                     "margin_baseline": float(g.margin_baseline.mean()),
                     "accuracy_baseline": float((g.margin_baseline > 0).mean()),
                     "accuracy_ablated": float((g.margin_ablated > 0).mean())})
    s = pd.DataFrame(summ)
    s.to_csv(ROOT / f"results/tables/{a.tag}_head_ablation_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== head ablation (C > 0 = moved back toward the truth) ===")
    print(s.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
