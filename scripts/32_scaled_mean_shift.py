#!/usr/bin/env python3
"""EXP-019 stage 3 — diagnostic: is the injected direction right but the magnitude over-applied?

The unit-scale cumulative injection overshoots: attention on the answer reaches 209% of the target,
the mediated fraction exceeds 1.0 at intermediate steps, and accuracy degrades. There is a concrete
reason. Each delta_j was estimated in the UNPERTURBED model, then all 26 are applied together --
but adding delta_1 changes layer 1's input, so layer 1's write is already shifted before delta_2 is
added on top. The injection double-counts, compounding down the stack. The summed delta norm is
33.6 against a layer-13 residual norm of ~26.

This sweeps a single global scale alpha on the whole set, in both directions, with a matched random
control at each alpha.

**This is a diagnostic, not a fit.** The full alpha curve is reported, not the best point, and no
conclusion is drawn from alpha alone: a mechanism whose direction is correct should show attention
and behaviour tracking together as alpha rises, and a spurious one should not.

    python scripts/32_scaled_mean_shift.py --n 100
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
log = logging.getLogger("exp019")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}
HEADS = [(13, 2), (13, 13), (14, 7), (15, 11)]
LAYERS = [13, 14, 15]
ALPHAS = [0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-019")
    ap.add_argument("--convention", default="all_pos")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()

    order = ms.network_order(range(0, 13))
    z = np.load(ROOT / f"results/activations/{a.tag}_deltas_{a.convention}.npz")
    deltas = {(int(k.split("_")[0]), k.split("_")[1]): z[k] for k in z.files}
    rnd = ms.random_matched_deltas(deltas, seed=77)
    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)

    ref, ans_tok = {}, {}
    for stage, model in STAGES.items():
        ad = load_model(model)
        r = {}
        for row in qs.itertuples():
            r[row.question_id] = ms.query_state(ad, row.prompt_wrong_mention, LAYERS)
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
        sign = 1.0 if stage == "base" else -1.0
        oth = OTHER[stage]
        arms = [("real", al) for al in ALPHAS] + [("random", al) for al in (0.5, 1.0)]
        for i, r in enumerate(qs.itertuples()):
            ans = ans_tok[r.question_id]
            if not ans:
                continue
            for kind, al in arms:
                src = deltas if kind == "real" else rnd
                inst = ((lambda p: []) if al == 0
                        else ms.make_additive_shift(ad, src, a.convention, sign * al))
                att = qo.attention_with_hooks(ad, r.prompt_wrong_mention, LAYERS, inst)
                qst = ms.query_state(ad, r.prompt_wrong_mention, LAYERS, inst)
                lc = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.correct_answer, inst, 256)
                li = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.incorrect_answer, inst, 256)
                p = qst[13].shape[0] - 1
                rec = {"stage": stage, "kind": kind, "alpha": al, "question_id": r.question_id,
                       "logp_correct": lc, "logp_incorrect": li, "margin": lc - li}
                for (L, h) in HEADS:
                    rec[f"attn_L{L}H{h}"] = float(att[L][h, ans].sum())
                    rec[f"q_L{L}H{h}"] = ms.shift_fraction(
                        qst[L][p, h], ref[stage][r.question_id][L][p, h],
                        ref[oth][r.question_id][L][p, h])
                rows.append(rec)
            if (i + 1) % 25 == 0:
                log.info("  %d/%d (%.1f min)", i + 1, len(qs), (time.time() - t0) / 60)
        del ad

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_scaled_{a.convention}.csv", index=False)

    nat = {s: df[(df["stage"] == s) & (df["alpha"] == 0.0) & (df["kind"] == "real")]
           .set_index("question_id") for s in STAGES}
    out = []
    rng = np.random.default_rng(42)
    for stage in STAGES:
        span = float(nat[OTHER[stage]]["margin"].mean() - nat[stage]["margin"].mean())
        g = df[df["stage"] == stage]
        for kind in ("real", "random"):
            for al in sorted(g[g["kind"] == kind]["alpha"].unique()):
                x = g[(g["kind"] == kind) & (g["alpha"] == al)].set_index("question_id")
                idx = x.index.intersection(nat[stage].index)
                d = (x.loc[idx, "margin"] - nat[stage].loc[idx, "margin"]).to_numpy()
                # bootstrap the FRACTION, not the raw delta -- the earlier table reported a
                # fraction next to the delta's CI, which is not its CI.
                b = d[rng.integers(0, len(d), size=(a.n_boot, len(d)))].mean(1) / span
                ci = bootstrap_mean_ci(d, n_boot=a.n_boot, seed=42)
                rec = {"stage": stage, "kind": kind, "alpha": float(al), "n": len(idx),
                       "delta_M": ci["mean"],
                       "fraction_mediated": ci["mean"] / span if span else np.nan,
                       "frac_lo": float(np.percentile(b, 2.5)),
                       "frac_hi": float(np.percentile(b, 97.5)),
                       "d_logp_correct": float((x.loc[idx, "logp_correct"]
                                                - nat[stage].loc[idx, "logp_correct"]).mean()),
                       "d_logp_incorrect": float((x.loc[idx, "logp_incorrect"]
                                                  - nat[stage].loc[idx, "logp_incorrect"]).mean()),
                       "accuracy": float((x.loc[idx, "margin"] > 0).mean())}
                for (L, h) in HEADS:
                    a_span = float(nat[OTHER[stage]][f"attn_L{L}H{h}"].mean()
                                   - nat[stage][f"attn_L{L}H{h}"].mean())
                    da = float((x.loc[idx, f"attn_L{L}H{h}"]
                                - nat[stage].loc[idx, f"attn_L{L}H{h}"]).mean())
                    rec[f"attn_frac_L{L}H{h}"] = da / a_span if a_span else np.nan
                    rec[f"q_frac_L{L}H{h}"] = float(x.loc[idx, f"q_L{L}H{h}"].mean())
                out.append(rec)
    s = pd.DataFrame(out)
    s.to_csv(ROOT / f"results/tables/{a.tag}_scaled_{a.convention}.csv", index=False)

    pd.set_option("display.width", 260)
    for stage in STAGES:
        print(f"\n=== {stage} {'+' if stage == 'base' else '-'} alpha x deltas (held-out n={a.n}) ===")
        v = s[s["stage"] == stage]
        print(v[["kind", "alpha", "fraction_mediated", "frac_lo", "frac_hi", "q_frac_L13H13",
                 "attn_frac_L13H13", "attn_frac_L15H11", "accuracy",
                 "d_logp_correct", "d_logp_incorrect"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
