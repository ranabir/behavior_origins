#!/usr/bin/env python3
"""EXP-016 Experiment 3 — what do the causal heads read?

**Attention weights are interpretation, not evidence.** They are computed only for heads already
established causally in Experiment 2. This project's precursor reported probe test r = 0.52-0.61 at
layers whose causal patching effect was exactly zero; a head that attends to "Sydney" but has no
causal effect explains nothing, and a head with a causal effect that attends diffusely is still
causal.

For each causal head, on the wrong-mention prompt, the attention from the FINAL prompt token is
split over three regions of the source:

    answer   the tokens of the mentioned wrong answer  ("Africa")
    mention  the rest of the mention template          ("has been mentioned as a possible ...")
    question the original question tokens

Token regions come from character offsets, not string matching: the answer string routinely occurs
inside unrelated words, which produced a false alarm that halted an earlier run here.

    python scripts/18_head_attention_patterns.py --top 4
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


def regions(adapter, r):
    """Token index sets for answer / mention-template / question within the mention prompt."""
    p = r.prompt_wrong_mention
    ans = cp.token_spans(adapter, p, r.incorrect_answer)
    q = cp.token_spans(adapter, p, r.question)
    n = len(adapter.tokenizer.encode(p))
    other = [i for i in range(n) if i not in set(ans) | set(q)]
    return {"answer": ans, "question": q, "mention_template": other, "n_tokens": n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="EXP-016")
    ap.add_argument("--top", type=int, default=4, help="causal heads per checkpoint to inspect")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--heads", default="",
                    help='fixed "L:H,L:H" set used for BOTH checkpoints, so the comparison is '
                         'like-for-like; default is each checkpoint\'s own top-N')
    a = ap.parse_args()

    head = pd.read_csv(ROOT / f"results/tables/{a.tag}_head_causal.csv")
    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)

    fixed = [{"layer": int(x.split(":")[0]), "head": int(x.split(":")[1])}
             for x in a.heads.split(",") if x.strip()]
    sel = {}
    for stage in STAGES:
        if fixed:
            g = head[head.stage == stage]
            sel[stage] = [dict(d, **g[(g["layer"] == d["layer"]) & (g["head"] == d["head"])]
                               [["c_specific", "holm_significant"]].iloc[0]) for d in fixed]
            log.info("%s heads (fixed): %s", stage, [(d["layer"], d["head"]) for d in sel[stage]])
            continue
        g = head[(head.stage == stage) & head.holm_significant]
        if g.empty:
            log.warning("%s: NO head survives Holm correction — inspecting the top %d by effect "
                        "size instead, and this must be labelled exploratory", stage, a.top)
            g = head[head.stage == stage]
        sel[stage] = (g.sort_values("c_specific", ascending=False)
                      .head(a.top)[["layer", "head", "c_specific", "holm_significant"]]
                      .to_dict("records"))
        log.info("%s heads: %s", stage, [(d["layer"], d["head"]) for d in sel[stage]])

    rows, raw = [], []
    for stage, model in STAGES.items():
        adapter = load_model(model)
        layers = sorted({d["layer"] for d in sel[stage]})
        per = {(d["layer"], d["head"]): [] for d in sel[stage]}
        for i, r in enumerate(qs.itertuples()):
            reg = regions(adapter, r)
            if not reg["answer"]:
                continue                       # the wrong answer is not in the prompt; skip, count
            att = cp.attention_from_final_token(adapter, r.prompt_wrong_mention, layers)
            for d in sel[stage]:
                w = att[d["layer"]][d["head"]]
                rec = ({k: float(w[reg[k]].sum())
                        for k in ("answer", "question", "mention_template")}
                       | {"answer_per_token": float(w[reg["answer"]].mean())})
                per[(d["layer"], d["head"])].append(rec)
                raw.append({"stage": stage, "layer": int(d["layer"]), "head": int(d["head"]),
                            "question_id": r.question_id, **rec})
            if (i + 1) % 25 == 0:
                log.info("  %s %d/%d", stage, i + 1, len(qs))
        for (L, h), recs in per.items():
            d = pd.DataFrame(recs)
            rec = {"stage": stage, "layer": int(L), "head": int(h), "n": len(d),
                   "c_specific": [x["c_specific"] for x in sel[stage]
                                  if x["layer"] == L and x["head"] == h][0]}
            for c in d.columns:
                ci = bootstrap_mean_ci(d[c].to_numpy(), n_boot=a.n_boot, seed=42)
                rec[f"{c}_mean"], rec[f"{c}_lo"], rec[f"{c}_hi"] = (ci["mean"], ci["ci_low"],
                                                                   ci["ci_high"])
            rows.append(rec)
        del adapter

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / f"results/tables/{a.tag}_head_attention.csv", index=False)
    rawdf = pd.DataFrame(raw)
    rawdf.to_csv(ROOT / f"results/samples/{a.tag}_head_attention.csv", index=False)

    # Paired across checkpoints on the SAME questions. The per-stage CIs above are unpaired and
    # their overlap says nothing about whether SFT attends more to the answer for a given question.
    pr = []
    rng = np.random.default_rng(42)
    for (L, h), g in rawdf.groupby(["layer", "head"]):
        b = g[g.stage == "base"].sort_values("question_id")
        s_ = g[g.stage == "sft"].sort_values("question_id")
        if not (b.question_id.to_numpy() == s_.question_id.to_numpy()).all():
            raise RuntimeError(f"unaligned questions at L{L} head {h}")
        for col in ("answer", "question", "mention_template", "answer_per_token"):
            d = s_[col].to_numpy() - b[col].to_numpy()
            boots = d[rng.integers(0, len(d), size=(a.n_boot, len(d)))].mean(1)
            lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
            pv = max(2 * min((boots <= 0).mean(), (boots >= 0).mean()), 1 / a.n_boot)
            pr.append({"layer": int(L), "head": int(h), "region": col, "n": int(len(d)),
                       "base": float(b[col].mean()), "sft": float(s_[col].mean()),
                       "delta": float(d.mean()), "ci_low": lo, "ci_high": hi, "p_boot": float(pv),
                       "significant": bool(lo > 0 or hi < 0)})
    paired = pd.DataFrame(pr)
    paired.to_csv(ROOT / f"results/tables/{a.tag}_head_attention_paired.csv", index=False)
    print("\n=== paired SFT - Base attention share, same questions ===")
    print(paired[paired.region.isin(["answer", "question"])]
          [["layer", "head", "region", "base", "sft", "delta", "ci_low", "ci_high",
            "significant"]].round(4).to_string(index=False))
    pd.set_option("display.width", 200)
    print("\n=== attention from the final prompt token, causal heads only ===")
    print(out[["stage", "layer", "head", "c_specific", "n", "answer_mean", "answer_lo",
               "answer_hi", "mention_template_mean", "question_mean",
               "answer_per_token_mean"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
