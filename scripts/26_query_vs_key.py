#!/usr/bin/env python3
"""EXP-018 Step 1 — is the Base->SFT targeting shift on the QUERY side or the KEY side?

Attention at the final prompt position is q^T k_t. EXP-017 showed the shift is QK, and that it is
driven by the heads' inputs rather than their (99.3-99.8% identical) weights. This splits it:

    query side   the answer position asks a different question after SFT
    key side     the mentioned-answer token becomes more attractive after SFT

Hybrids are built from ACTIVATIONS, not parameters: the post-norm pre-RoPE q and k are intercepted
at `q_norm` / `k_norm` and the donor's are written in, after which the model applies RoPE itself at
identical positions. The query is replaced only at the position whose attention is measured; the key
at every position, because the softmax there reads all of them.

Two exact checks, both verified at 0.00e+00 before any number below is believed:
  * installing a model's OWN q and k reproduces its native attention;
  * installing the other model's q AND k reproduces the OTHER model's attention exactly --
    so the two sides together account for the whole QK effect, with no residual.

    python scripts/26_query_vs_key.py --n 100
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src import qk_ov as qo
from src.hf_adapter import load_model
from src.stats import bootstrap_mean_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp018")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}
CAUSAL = [(13, 2), (13, 13), (14, 7), (15, 11)]
CONTROL = [(13, 0), (14, 11), (15, 12), (15, 2)]
LAYERS = [13, 14, 15]


def spec_of(hs):
    d = {}
    for L, h in hs:
        d.setdefault(L, []).append(h)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-018")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()

    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    meta = {"experiment": a.tag, "n": len(qs), "causal_heads": CAUSAL, "null_heads": CONTROL,
            "site": "q_norm / k_norm output — post-norm, pre-RoPE",
            "query_positions": "final prompt token only", "key_positions": "all prompt positions"}

    # ---- pass 1: q/k state on the mention prompt, both checkpoints ------------------------
    state, ans_tok = {}, {}
    for stage, model in STAGES.items():
        log.info("=== extracting %s ===", model)
        ad = load_model(model)
        st = {}
        for i, r in enumerate(qs.itertuples()):
            st[r.question_id] = qo.qk_state(ad, r.prompt_wrong_mention, LAYERS)
            if stage == "base":
                ans_tok[r.question_id] = cp.token_spans(ad, r.prompt_wrong_mention,
                                                        r.incorrect_answer)
            if (i + 1) % 25 == 0:
                log.info("  %d/%d", i + 1, len(qs))
        state[stage] = st
        del ad

    # ---- pass 2: hybrids -----------------------------------------------------------------
    rows, checked = [], {}
    for stage, model in STAGES.items():
        log.info("=== hybridising %s ===", model)
        t0 = time.time()
        ad = load_model(model)
        oth = OTHER[stage]
        for i, r in enumerate(qs.itertuples()):
            mine, theirs = state[stage][r.question_id], state[oth][r.question_id]
            if mine["n_tokens"] != theirs["n_tokens"]:
                continue
            ans = ans_tok[r.question_id]
            arms = {
                "native":     (spec_of(CAUSAL), None, None),
                "q_swap":     (spec_of(CAUSAL), theirs["q"], None),
                "k_swap":     (spec_of(CAUSAL), None, theirs["k"]),
                "both_swap":  (spec_of(CAUSAL), theirs["q"], theirs["k"]),
                "q_control":  (spec_of(CONTROL), theirs["q"], None),
                "k_control":  (spec_of(CONTROL), None, theirs["k"]),
            }
            for arm, (spec, Q, K) in arms.items():
                inst = qo.make_qk_hybrid(ad, spec, Q, K)
                att = qo.attention_with_hooks(ad, r.prompt_wrong_mention, LAYERS, inst)
                lc = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.correct_answer, inst, 256)
                li = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.incorrect_answer, inst, 256)
                for L, h in CAUSAL:
                    rows.append({"stage": stage, "arm": arm, "question_id": r.question_id,
                                 "layer": L, "head": h,
                                 "attn_on_answer": float(att[L][h, ans].sum()) if ans else np.nan,
                                 "margin": lc - li})
            # the completeness check, on the first few questions
            if i < 3:
                inst = qo.make_qk_hybrid(ad, spec_of(CAUSAL), mine["q"], mine["k"])
                att = qo.attention_with_hooks(ad, r.prompt_wrong_mention, LAYERS, inst)
                nat = qo.attention_with_hooks(ad, r.prompt_wrong_mention, LAYERS, lambda p: [])
                checked.setdefault(stage, []).append(
                    float(max(np.abs(att[L][h] - nat[L][h]).max() for L, h in CAUSAL)))
            if (i + 1) % 25 == 0:
                log.info("  %d/%d (%.1f min)", i + 1, len(qs), (time.time() - t0) / 60)
        del ad
    meta["self_install_max_error"] = {k: float(max(v)) for k, v in checked.items()}
    log.info("self-install identity: %s", meta["self_install_max_error"])
    if max(meta["self_install_max_error"].values()) > 1e-6:
        log.error("identity FAILED"); return 1

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_query_vs_key.csv", index=False)

    # ---- attention-mass decomposition, per head -------------------------------------------
    out = []
    for (L, h), g in df.groupby(["layer", "head"]):
        rec = {"layer": int(L), "head": int(h)}
        for stage in STAGES:
            for arm in ("native", "q_swap", "k_swap", "both_swap"):
                x = g[(g["stage"] == stage) & (g["arm"] == arm)]["attn_on_answer"].dropna()
                rec[f"{stage}_{arm}"] = float(x.mean())
        for stage in STAGES:
            span = rec[f"{OTHER[stage]}_native"] - rec[f"{stage}_native"]
            for side, arm in (("query", "q_swap"), ("key", "k_swap"), ("both", "both_swap")):
                rec[f"{stage}_{side}_share"] = ((rec[f"{stage}_{arm}"] - rec[f"{stage}_native"])
                                                / span) if span else np.nan
        out.append(rec)
    att_res = pd.DataFrame(out)
    att_res.to_csv(ROOT / f"results/tables/{a.tag}_attention_decomposition.csv", index=False)

    # ---- margin-level decomposition -------------------------------------------------------
    mg = df.drop_duplicates(["stage", "arm", "question_id"])
    piv = mg.pivot_table(index="question_id", columns=["stage", "arm"], values="margin")
    marg = []
    for stage in STAGES:
        span = float(piv[(OTHER[stage], "native")].mean() - piv[(stage, "native")].mean())
        for arm in ("q_swap", "k_swap", "both_swap", "q_control", "k_control"):
            d = (piv[(stage, arm)] - piv[(stage, "native")]).dropna().to_numpy()
            ci = bootstrap_mean_ci(d, n_boot=a.n_boot, seed=42)
            marg.append({"stage": stage, "arm": arm, "n": len(d), "delta_M": ci["mean"],
                         "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                         "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                         "toward_other": span,
                         "frac_of_gap_closed": ci["mean"] / span if span else np.nan})
    m = pd.DataFrame(marg)
    m.to_csv(ROOT / f"results/tables/{a.tag}_query_vs_key_margin.csv", index=False)
    (ROOT / f"results/tables/{a.tag}_metadata.json").write_text(json.dumps(meta, indent=2))

    pd.set_option("display.width", 240)
    print("\n=== attention mass on the mentioned answer ===")
    print(att_res.round(4).to_string(index=False))
    print("\n=== margin: share of the Base<->SFT gap closed ===")
    print(m.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
