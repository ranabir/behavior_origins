#!/usr/bin/env python3
"""EXP-017 section 5 — what do the causal heads WRITE after reading the candidate answer?

Descriptive support for the causal hybridisation, not a substitute for it. For each causal head,
on the wrong-mention prompt, decompose the head's write into the part contributed by the
candidate-answer token positions:

    z = ( sum_{t in answer tokens} a_t v_t ) W_O^h

and report it three ways, because any one alone is confounded:

    write_norm_from_answer     magnitude — confounded with the checkpoint's activation scale
    alignment_from_answer      cosine with v_answer — scale-free, but blind to size
    logit_effect_from_answer   z . v_answer — the product, in logit units

    v_answer = W_U[first token of the false answer] - W_U[first token of the true answer]

First token only, and labelled: the head's write at the final prompt token can only move the first
generated token's logits, so a multi-token direction would not correspond to anything the
intervention can move.

    python scripts/22_ov_write_analysis.py --n 100
"""
import argparse, logging, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src import qk_ov as qo
from src.hf_adapter import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp017")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
CAUSAL = [(13, 2), (13, 13), (14, 7), (15, 11)]
LAYERS = [13, 14, 15]
# pure OV first, then the mixed a*v quantities which are confounded with QK (see src/qk_ov.py)
PURE_OV = ["v_norm_at_answer", "per_token_write_norm", "per_token_logit_effect",
           "alignment_from_answer"]
# logit_effect_per_attn is an ATTENTION-WEIGHTED mean of the per-token effects. It is linear (so it
# is not distorted the way a norm is), but its weights are a_t -- so any reweighting *within* the
# answer span is still QK. It rises 5-15% against 2-3% for the unweighted per-token effect, and the
# difference between those two numbers is precisely the within-span attention shift. Filed as mixed.
MIXED = ["logit_effect_per_attn", "attn_on_answer", "write_norm_from_answer", "write_norm_total",
         "logit_effect_from_answer", "logit_effect_total"]
COLS = PURE_OV + MIXED


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-017")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()

    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    spec = {}
    for L, h in CAUSAL:
        spec.setdefault(L, []).append(h)

    rows = []
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        adapter = load_model(model)
        for i, r in enumerate(qs.itertuples()):
            ans = cp.token_spans(adapter, r.prompt_wrong_mention, r.incorrect_answer)
            if not ans:
                continue
            st = qo.qk_ov_state(adapter, r.prompt_wrong_mention, LAYERS)
            v = qo.answer_direction(adapter, r.correct_answer, r.incorrect_answer)
            for rec in qo.ov_write_analysis(adapter, st, spec, ans, v):
                rows.append({"stage": stage, "question_id": r.question_id,
                             "n_answer_tokens": len(ans), **rec})
            if (i + 1) % 25 == 0:
                log.info("  %d/%d", i + 1, len(qs))
        del adapter

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_ov_write.csv", index=False)

    # paired across checkpoints, same questions
    out, rng = [], np.random.default_rng(42)
    for (L, h), g in df.groupby(["layer", "head"]):
        b = g[g.stage == "base"].sort_values("question_id")
        s = g[g.stage == "sft"].sort_values("question_id")
        if not (b.question_id.to_numpy() == s.question_id.to_numpy()).all():
            raise RuntimeError(f"unaligned at L{L}H{h}")
        for c in COLS:
            d = s[c].to_numpy() - b[c].to_numpy()
            d = d[np.isfinite(d)]
            boots = d[rng.integers(0, len(d), size=(a.n_boot, len(d)))].mean(1)
            lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
            out.append({"layer": int(L), "head": int(h), "metric": c, "n": int(len(d)),
                        "base": float(b[c].mean()), "sft": float(s[c].mean()),
                        "delta": float(d.mean()), "ci_low": lo, "ci_high": hi,
                        "rel_change": float(d.mean() / abs(b[c].mean()))
                        if b[c].mean() else np.nan,
                        "significant": bool(lo > 0 or hi < 0)})
    res = pd.DataFrame(out)
    res["measure_kind"] = np.where(res.metric.isin(PURE_OV), "pure_OV", "mixed_a_times_v")
    res.to_csv(ROOT / f"results/tables/{a.tag}_ov_write_paired.csv", index=False)

    pd.set_option("display.width", 220)
    for c in COLS:
        tag = "PURE OV" if c in PURE_OV else "MIXED a*v — confounded with QK"
        print(f"\n=== {c}  [{tag}]  (paired, SFT − Base) ===")
        print(res[res.metric == c][["layer", "head", "n", "base", "sft", "delta", "ci_low",
                                    "ci_high", "rel_change", "significant"]]
              .round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
