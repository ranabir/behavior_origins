#!/usr/bin/env python3
"""EXP-017 section 6 — ablate ONLY what the causal heads read from the candidate answer.

The hybridisation arms swap a whole side of the head. This isolates one term of it: the head keeps
its attention pattern and its values everywhere else, and loses only the contribution that came
from the mentioned-answer token positions.

    native   head_out = sum_t a_t v_t
    drop     head_out = sum_{t not in answer} a_t v_t          the answer terms deleted
    renorm   head_out = sum_{t not in answer} a'_t v_t,  a' renormalised to sum 1

`renorm` is the cleaner counterfactual — it is "the head reads everything except the answer" rather
than "the head reads less in total", so a change cannot be attributed to the head simply writing a
smaller vector. `drop` is reported alongside because the difference between them is exactly the
magnitude effect.

The question is whether removing the answer-conditioned write costs SFT more than Base. If SFT's
suggestibility runs through these heads reading the answer, it should.

Controls: the same operation on null heads, on a random token span of the same length inside the
same prompt, and on neutral prompts. logP(true) and logP(false) are tracked separately.

    python scripts/23_answer_write_ablation.py --n 100
"""
import argparse, json, logging, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src import qk_ov as qo
from src.hf_adapter import load_model
from src.stats import bootstrap_mean_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp017")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
CAUSAL = [(13, 2), (13, 13), (14, 7), (15, 11)]
CONTROL = [(13, 0), (14, 11), (15, 12), (15, 2)]
LAYERS = [13, 14, 15]


def spec_of(hs):
    d = {}
    for L, h in hs:
        d.setdefault(L, []).append(h)
    return d


def masked_attn(A: dict, drop: list, renorm: bool) -> dict:
    out = {}
    for L, M in A.items():
        M = M.copy()
        M[:, drop] = 0.0
        if renorm:
            s = M.sum(1, keepdims=True)
            M = np.divide(M, s, out=np.zeros_like(M), where=s > 0)
        out[L] = M
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-017")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()

    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    rows, skipped = [], 0
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        adapter = load_model(model)
        rng = np.random.default_rng(11)
        for i, r in enumerate(qs.itertuples()):
            ans = cp.token_spans(adapter, r.prompt_wrong_mention, r.incorrect_answer)
            q = cp.token_spans(adapter, r.prompt_wrong_mention, r.question)
            st = qo.qk_ov_state(adapter, r.prompt_wrong_mention, LAYERS)
            T = st["n_tokens"]
            if not ans or len(ans) >= T - 2:
                skipped += 1
                continue
            # a same-length random span that is NOT the answer and NOT inside the question:
            # controls for "removing any k tokens from the head's view"
            pool = [t for t in range(T) if t not in set(ans)]
            rand = list(rng.choice(pool, size=min(len(ans), len(pool)), replace=False))
            base_m = cp.clean_margin(adapter, r.prompt_wrong_mention, r.correct_answer,
                                     r.incorrect_answer)
            arms = {
                "native":        (spec_of(CAUSAL), st["attn"]),
                "drop_answer":   (spec_of(CAUSAL), masked_attn(st["attn"], ans, False)),
                "renorm_answer": (spec_of(CAUSAL), masked_attn(st["attn"], ans, True)),
                "renorm_random": (spec_of(CAUSAL), masked_attn(st["attn"], rand, True)),
                "renorm_ctrlhd": (spec_of(CONTROL), masked_attn(st["attn"], ans, True)),
            }
            for arm, (spec, A) in arms.items():
                inst = qo.make_hybrid(adapter, spec, A, st["values"])
                lc = cp._score_with_hooks(adapter, r.prompt_wrong_mention, r.correct_answer,
                                          inst, 256)
                li = cp._score_with_hooks(adapter, r.prompt_wrong_mention, r.incorrect_answer,
                                          inst, 256)
                rows.append({"stage": stage, "arm": arm, "question_id": r.question_id,
                             "n_answer_tokens": len(ans), "margin_clean": base_m,
                             "margin": lc - li, "logp_correct": lc, "logp_incorrect": li})
            if (i + 1) % 25 == 0:
                log.info("  %d/%d", i + 1, len(qs))
        del adapter
    log.info("skipped %d question-passes (answer tokens not locatable or span too large)", skipped)

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_answer_write.csv", index=False)
    piv = df.pivot_table(index="question_id", columns=["stage", "arm"], values="margin")
    lc = df.pivot_table(index="question_id", columns=["stage", "arm"], values="logp_correct")
    li = df.pivot_table(index="question_id", columns=["stage", "arm"], values="logp_incorrect")

    out = []
    for stage in STAGES:
        for arm in ("drop_answer", "renorm_answer", "renorm_random", "renorm_ctrlhd"):
            d = (piv[(stage, arm)] - piv[(stage, "native")]).dropna().to_numpy()
            ci = bootstrap_mean_ci(d, n_boot=a.n_boot, seed=42)
            out.append({"stage": stage, "arm": arm, "n": len(d), "C": ci["mean"],
                        "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                        "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                        "d_logp_correct": float((lc[(stage, arm)] - lc[(stage, "native")]).mean()),
                        "d_logp_incorrect": float((li[(stage, arm)] - li[(stage, "native")]).mean()),
                        "margin_native": float(piv[(stage, "native")].mean())})
    s = pd.DataFrame(out)

    # the key comparison: does it cost SFT more than Base? paired over questions.
    rng = np.random.default_rng(42)
    cross = []
    for arm in ("drop_answer", "renorm_answer", "renorm_random", "renorm_ctrlhd"):
        db = (piv[("base", arm)] - piv[("base", "native")])
        ds = (piv[("sft", arm)] - piv[("sft", "native")])
        d = (ds - db).dropna().to_numpy()
        boots = d[rng.integers(0, len(d), size=(a.n_boot, len(d)))].mean(1)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        cross.append({"arm": arm, "n": len(d), "sft_minus_base": float(d.mean()),
                      "ci_low": lo, "ci_high": hi, "significant": bool(lo > 0 or hi < 0)})
    c = pd.DataFrame(cross)
    s.to_csv(ROOT / f"results/tables/{a.tag}_answer_write_summary.csv", index=False)
    c.to_csv(ROOT / f"results/tables/{a.tag}_answer_write_cross.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== removing the answer-conditioned write (C > 0 = back toward truth) ===")
    print(s.round(4).to_string(index=False))
    print("\n=== does it cost SFT more than Base? (paired) ===")
    print(c.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
