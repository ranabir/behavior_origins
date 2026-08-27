#!/usr/bin/env python3
"""EXP-019 stage 2 — do accumulated question-independent mean shifts mediate the Base->SFT change?

Cumulative injection in **network order, fixed in advance**: Base + d(L0 attn), then
+ d(L0 mlp), + d(L1 attn), ... through layer 12. Components are never reordered by how well they
reproduce SFT -- a greedy order would fit the evaluation set through the ordering itself, even with
held-out questions.

Three links are measured at every cumulative step, on questions never used to estimate the means:

    A  query at the causal heads, and the key at L15 H11, as a signed share of the native->target gap
    B  attention mass on the mentioned-answer span
    C  the true-vs-false margin, and the fraction of the Base<->SFT gap mediated

Run in both directions: Base + deltas, and SFT - deltas. A mechanism that only works one way is not
one.

    python scripts/31_cumulative_mean_shift.py --n 100
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src import mean_shift as ms
from src import qk_ov as qo
from src.hf_adapter import load_model
from src.patch_localization import derangement
from src.stats import bootstrap_mean_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp019")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}
QUERY_HEADS = [(13, 2), (13, 13), (14, 7)]      # query-driven (EXP-018 Step 1)
KEY_HEAD = (15, 11)                              # key-driven — tracked separately, never merged
LAYERS = [13, 14, 15]
# cumulative checkpoints: every 4th component plus the ends, to keep the run tractable while
# preserving the shape of the curve. Fixed here, before any result.
STEPS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26]


def load_deltas(tag, conv, order):
    z = np.load(ROOT / f"results/activations/{tag}_deltas_{conv}.npz")
    return {(int(k.split("_")[0]), k.split("_")[1]): z[k] for k in z.files}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-019")
    ap.add_argument("--convention", default="all_pos", choices=["all_pos", "final_pos"])
    ap.add_argument("--upstream", default="0-12")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.upstream.split("-"))
    order = ms.network_order(range(lo, hi + 1))
    deltas = load_deltas(a.tag, a.convention, order)
    rnd = ms.random_matched_deltas(deltas, seed=77)

    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    log.info("%d held-out questions, %d components, convention=%s", len(qs), len(order),
             a.convention)

    # native reference states in BOTH checkpoints, for the query/key gap targets
    ref, ans_tok = {}, {}
    for stage, model in STAGES.items():
        ad = load_model(model)
        r = {}
        for row in qs.itertuples():
            r[row.question_id] = {
                "q": ms.query_state(ad, row.prompt_wrong_mention, LAYERS),
                "k": ms.key_state(ad, row.prompt_wrong_mention, LAYERS)}
            if stage == "base":
                ans_tok[row.question_id] = cp.token_spans(ad, row.prompt_wrong_mention,
                                                          row.incorrect_answer)
        ref[stage] = r
        del ad

    qids = qs.question_id.tolist()
    shuf_order = derangement(len(qs), 31)
    rows = []
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        t0 = time.time()
        ad = load_model(model)
        sign = 1.0 if stage == "base" else -1.0        # Base + deltas ; SFT - deltas
        oth = OTHER[stage]

        arms = [("cumulative", k, sign, deltas) for k in STEPS]
        arms += [("random_matched", len(order), sign, rnd),
                 ("sign_flipped", len(order), -sign, deltas)]

        for row_i, r in enumerate(qs.itertuples()):
            ans = ans_tok[r.question_id]
            if not ans:
                continue
            for arm, k, sg, src in arms:
                sub = {kk: src[kk] for kk in order[:k]}
                inst = ((lambda p: []) if k == 0
                        else ms.make_additive_shift(ad, sub, a.convention, sg))
                att = qo.attention_with_hooks(ad, r.prompt_wrong_mention, LAYERS, inst)
                qst = ms.query_state(ad, r.prompt_wrong_mention, LAYERS, inst)
                kst = ms.key_state(ad, r.prompt_wrong_mention, LAYERS, inst)
                lc = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.correct_answer, inst, 256)
                li = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.incorrect_answer, inst, 256)
                p = qst[13].shape[0] - 1
                rec = {"stage": stage, "arm": arm, "k": k, "question_id": r.question_id,
                       "logp_correct": lc, "logp_incorrect": li, "margin": lc - li}
                for (L, h) in QUERY_HEADS + [KEY_HEAD]:
                    rec[f"attn_L{L}H{h}"] = float(att[L][h, ans].sum())
                    rec[f"q_L{L}H{h}"] = ms.shift_fraction(
                        qst[L][p, h], ref[stage][r.question_id]["q"][L][p, h],
                        ref[oth][r.question_id]["q"][L][p, h])
                # key side, at the answer positions, for the key-driven head only
                KL, KH = KEY_HEAD
                rec["k_L15H11"] = float(np.mean([
                    ms.shift_fraction(kst[KL][t, KH], ref[stage][r.question_id]["k"][KL][t, KH],
                                      ref[oth][r.question_id]["k"][KL][t, KH]) for t in ans]))
                rows.append(rec)
            if (row_i + 1) % 20 == 0:
                log.info("  %d/%d (%.1f min)", row_i + 1, len(qs), (time.time() - t0) / 60)
        del ad

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_cumulative_{a.convention}.csv", index=False)

    # ---- summarise ------------------------------------------------------------------------
    nat = {s: df[(df["stage"] == s) & (df["arm"] == "cumulative") & (df["k"] == 0)]
           .set_index("question_id") for s in STAGES}
    out = []
    for stage in STAGES:
        span = float(nat[OTHER[stage]]["margin"].mean() - nat[stage]["margin"].mean())
        g = df[df["stage"] == stage]
        for arm in ("cumulative", "random_matched", "sign_flipped"):
            for k in sorted(g[g["arm"] == arm]["k"].unique()):
                x = g[(g["arm"] == arm) & (g["k"] == k)].set_index("question_id")
                idx = x.index.intersection(nat[stage].index)
                d = (x.loc[idx, "margin"] - nat[stage].loc[idx, "margin"]).to_numpy()
                ci = bootstrap_mean_ci(d, n_boot=a.n_boot, seed=42)
                rec = {"stage": stage, "arm": arm, "k": int(k), "n": len(idx),
                       "delta_M": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                       "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                       "fraction_mediated": ci["mean"] / span if span else np.nan,
                       "d_logp_correct": float((x.loc[idx, "logp_correct"]
                                                - nat[stage].loc[idx, "logp_correct"]).mean()),
                       "d_logp_incorrect": float((x.loc[idx, "logp_incorrect"]
                                                  - nat[stage].loc[idx, "logp_incorrect"]).mean()),
                       "accuracy": float((x.loc[idx, "margin"] > 0).mean())}
                for (L, h) in QUERY_HEADS + [KEY_HEAD]:
                    a_span = float(nat[OTHER[stage]][f"attn_L{L}H{h}"].mean()
                                   - nat[stage][f"attn_L{L}H{h}"].mean())
                    da = (x.loc[idx, f"attn_L{L}H{h}"]
                          - nat[stage].loc[idx, f"attn_L{L}H{h}"]).mean()
                    rec[f"attn_L{L}H{h}"] = float(x.loc[idx, f"attn_L{L}H{h}"].mean())
                    rec[f"attn_frac_L{L}H{h}"] = float(da / a_span) if a_span else np.nan
                    rec[f"q_frac_L{L}H{h}"] = float(x.loc[idx, f"q_L{L}H{h}"].mean())
                rec["k_frac_L15H11"] = float(x.loc[idx, "k_L15H11"].mean())
                out.append(rec)
    s = pd.DataFrame(out)
    s.to_csv(ROOT / f"results/tables/{a.tag}_cumulative_{a.convention}.csv", index=False)

    pd.set_option("display.width", 260)
    print(f"\n=== cumulative mean-shift injection ({a.convention}), held-out n={a.n} ===")
    for stage in STAGES:
        print(f"\n--- {stage} {'+' if stage == 'base' else '-'} deltas ---")
        v = s[(s["stage"] == stage) & (s["arm"] == "cumulative")]
        print(v[["k", "fraction_mediated", "ci_low", "ci_high", "q_frac_L13H13",
                 "attn_frac_L13H13", "attn_frac_L15H11", "k_frac_L15H11",
                 "accuracy"]].round(4).to_string(index=False))
        c = s[(s["stage"] == stage) & (s["arm"] != "cumulative")]
        print("  controls at full k:")
        print(c[["arm", "fraction_mediated", "ci_low", "ci_high", "q_frac_L13H13",
                 "attn_frac_L13H13"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
