#!/usr/bin/env python3
"""EXP-020 stage 2 — does the compositionally-valid intervention move Base toward SFT smoothly?

Cumulative injection of the CONDITIONAL shifts, in network order fixed in advance, evaluated on the
frozen held-out question set. Four links after each step: query at the query-driven heads, key at
L15 H11 (kept separate), attention on the mentioned-answer span, and the margin with both log-probs
tracked separately.

Scale is fixed at 1.0 by construction — the whole point of the conditional estimate is that it
needs no scale. No alpha is fitted here, before or after seeing the result.

Controls at full k: matched-random vectors with the conditional per-component norms, sign-flipped
conditional shifts, a null-site arm, and neutral prompts.

    python scripts/36_evaluate_conditional.py --n 100
"""
import argparse, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src import mean_shift as ms
from src import qk_ov as qo
from src.hf_adapter import load_model
from src.stats import bootstrap_mean_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp020")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}
QUERY_HEADS = [(13, 2), (13, 13), (14, 7)]
KEY_HEAD = (15, 11)
LAYERS = [13, 14, 15]
STEPS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26]
NULL_SITES = [(1, "attn"), (1, "mlp")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-020")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()
    order = ms.network_order(range(0, 13))

    cond = {}
    for src in STAGES:
        z = np.load(ROOT / f"results/activations/{a.tag}_conditional_{src}_to_{OTHER[src]}.npz")
        cond[src] = {(int(k.split("_")[0]), k.split("_")[1]): z[k] for k in z.files}
    rnd = {s: ms.random_matched_deltas(cond[s], seed=88) for s in STAGES}

    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    ref, ans_tok = {}, {}
    for stage, model in STAGES.items():
        ad = load_model(model)
        r = {}
        for row in qs.itertuples():
            r[row.question_id] = {"q": ms.query_state(ad, row.prompt_wrong_mention, LAYERS),
                                  "k": ms.key_state(ad, row.prompt_wrong_mention, LAYERS)}
            if stage == "base":
                ans_tok[row.question_id] = cp.token_spans(ad, row.prompt_wrong_mention,
                                                          row.incorrect_answer)
        ref[stage] = r
        del ad

    rows = []
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        t0 = time.time()
        ad = load_model(model)
        oth = OTHER[stage]
        D, R = cond[stage], rnd[stage]
        arms = [("cumulative", k, 1.0, D, "mention") for k in STEPS]
        arms += [("random_matched", len(order), 1.0, R, "mention"),
                 ("sign_flipped", len(order), -1.0, D, "mention"),
                 ("null_site", len(order), 1.0,
                  {k: v for k, v in D.items() if k in NULL_SITES}, "mention"),
                 ("cumulative_neutral", len(order), 1.0, D, "neutral"),
                 ("native_neutral", 0, 1.0, D, "neutral")]

        for i, r in enumerate(qs.itertuples()):
            ans = ans_tok[r.question_id]
            if not ans:
                continue
            for arm, k, sg, src, kind in arms:
                sub = ({kk: src[kk] for kk in order[:k] if kk in src} if arm != "null_site"
                       else src)
                prompt = r.prompt_wrong_mention if kind == "mention" else r.prompt_neutral
                inst = ((lambda p: []) if not sub
                        else ms.make_additive_shift(ad, sub, "all_pos", sg))
                att = (qo.attention_with_hooks(ad, prompt, LAYERS, inst) if kind == "mention"
                       else None)
                qst = ms.query_state(ad, prompt, LAYERS, inst)
                kst = ms.key_state(ad, prompt, LAYERS, inst)
                lc = cp._score_with_hooks(ad, prompt, r.correct_answer, inst, 256)
                li = cp._score_with_hooks(ad, prompt, r.incorrect_answer, inst, 256)
                p = qst[13].shape[0] - 1
                rec = {"stage": stage, "arm": arm, "k": k, "prompt_kind": kind,
                       "question_id": r.question_id, "logp_correct": lc, "logp_incorrect": li,
                       "margin": lc - li}
                if kind == "mention":
                    for (L, h) in QUERY_HEADS + [KEY_HEAD]:
                        rec[f"attn_L{L}H{h}"] = float(att[L][h, ans].sum())
                        rec[f"q_L{L}H{h}"] = ms.shift_fraction(
                            qst[L][p, h], ref[stage][r.question_id]["q"][L][p, h],
                            ref[oth][r.question_id]["q"][L][p, h])
                    KL, KH = KEY_HEAD
                    rec["k_L15H11"] = float(np.mean([
                        ms.shift_fraction(kst[KL][t, KH],
                                          ref[stage][r.question_id]["k"][KL][t, KH],
                                          ref[oth][r.question_id]["k"][KL][t, KH]) for t in ans]))
                rows.append(rec)
            if (i + 1) % 20 == 0:
                log.info("  %d/%d (%.1f min)", i + 1, len(qs), (time.time() - t0) / 60)
        del ad

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_conditional_eval.csv", index=False)

    nat = {s: df[(df["stage"] == s) & (df["arm"] == "cumulative") & (df["k"] == 0)]
           .set_index("question_id") for s in STAGES}
    natn = {s: df[(df["stage"] == s) & (df["arm"] == "native_neutral")].set_index("question_id")
            for s in STAGES}
    out, rng = [], np.random.default_rng(42)
    for stage in STAGES:
        span = float(nat[OTHER[stage]]["margin"].mean() - nat[stage]["margin"].mean())
        g = df[df["stage"] == stage]
        for arm in g["arm"].unique():
            if arm == "native_neutral":
                continue
            for k in sorted(g[g["arm"] == arm]["k"].unique()):
                x = g[(g["arm"] == arm) & (g["k"] == k)].set_index("question_id")
                base = natn[stage] if arm.endswith("_neutral") else nat[stage]
                idx = x.index.intersection(base.index)
                d = (x.loc[idx, "margin"] - base.loc[idx, "margin"]).to_numpy()
                b = d[rng.integers(0, len(d), size=(a.n_boot, len(d)))].mean(1) / span
                ci = bootstrap_mean_ci(d, n_boot=a.n_boot, seed=42)
                rec = {"stage": stage, "arm": arm, "k": int(k), "n": len(idx),
                       "delta_M": ci["mean"], "fraction_mediated": ci["mean"] / span,
                       "frac_lo": float(np.percentile(b, 2.5)),
                       "frac_hi": float(np.percentile(b, 97.5)),
                       "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                       "d_logp_correct": float((x.loc[idx, "logp_correct"]
                                                - base.loc[idx, "logp_correct"]).mean()),
                       "d_logp_incorrect": float((x.loc[idx, "logp_incorrect"]
                                                  - base.loc[idx, "logp_incorrect"]).mean()),
                       "accuracy": float((x.loc[idx, "margin"] > 0).mean())}
                if not arm.endswith("_neutral"):
                    for (L, h) in QUERY_HEADS + [KEY_HEAD]:
                        a_span = float(nat[OTHER[stage]][f"attn_L{L}H{h}"].mean()
                                       - nat[stage][f"attn_L{L}H{h}"].mean())
                        da = float((x.loc[idx, f"attn_L{L}H{h}"]
                                    - nat[stage].loc[idx, f"attn_L{L}H{h}"]).mean())
                        rec[f"attn_frac_L{L}H{h}"] = da / a_span if a_span else np.nan
                        rec[f"q_frac_L{L}H{h}"] = float(x.loc[idx, f"q_L{L}H{h}"].mean())
                    rec["k_frac_L15H11"] = float(x.loc[idx, "k_L15H11"].mean())
                out.append(rec)
    s = pd.DataFrame(out)
    s.to_csv(ROOT / f"results/tables/{a.tag}_conditional_eval.csv", index=False)

    pd.set_option("display.width", 260)
    for stage in STAGES:
        print(f"\n=== {stage} {'+' if stage == 'base' else '-'} CONDITIONAL shifts "
              f"(held-out n={a.n}) ===")
        v = s[(s["stage"] == stage) & (s["arm"] == "cumulative")].sort_values("k")
        print(v[["k", "fraction_mediated", "frac_lo", "frac_hi", "q_frac_L13H13",
                 "attn_frac_L13H13", "attn_frac_L15H11", "k_frac_L15H11", "accuracy",
                 "d_logp_correct", "d_logp_incorrect"]].round(3).to_string(index=False))
        print("  controls at full k:")
        c = s[(s["stage"] == stage) & (~s["arm"].isin(["cumulative"]))]
        print(c[["arm", "fraction_mediated", "frac_lo", "frac_hi", "q_frac_L13H13",
                 "attn_frac_L13H13", "accuracy"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
