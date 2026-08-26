#!/usr/bin/env python3
"""EXP-018 Step 2 — which upstream component builds the SFT-style query at layer 13?

Step 1 found the targeting shift is mixed overall, but QUERY-dominant for the three earlier heads
(L13 H2 query share 1.14, L13 H13 0.79, L14 H7 0.84; L15 H11 is key-dominant at 0.80). The layer-13
heads' query is built entirely by layers 0-12, so that is where this traces.

The residual stream at the final prompt position decomposes as

    h = embed + sum_l attn_write_l + sum_l mlp_write_l

One component at a time is replaced with the other checkpoint's, and three things are measured, in
the order the causal chain requires:

    1. q_shift    how far the causal head's QUERY moves toward the other checkpoint,
                  projected on (q_other - q_native) so it is a signed share, not a distance
    2. attn_shift the resulting change in attention on the mentioned-answer span
    3. margin     the resulting change in the true-vs-false margin

A component counts only if all three move together. Selecting on representation difference alone is
exactly the mistake this project's precursor made (probe test r = 0.52-0.61 at layers whose causal
patching effect was zero), so a large q_shift with no margin effect is reported as a null.

    python scripts/27_trace_query_upstream.py --n 60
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
TARGETS = [(13, 2), (13, 13)]          # query-dominant heads whose input is built by layers 0-12
LAYERS = [13, 14, 15]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--upstream", default="0-12")
    ap.add_argument("--tag", default="EXP-018")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--analyze-only", action="store_true",
                    help="recompute tables from the saved per-question CSV; no model load")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.upstream.split("-"))
    up_layers = list(range(lo, hi + 1))
    comps = [(L, c) for L in up_layers for c in ("attn", "mlp")]

    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    log.info("%d questions, %d upstream components (layers %d-%d)", len(qs), len(comps), lo, hi)

    # ---- donors: upstream component writes, plus the reference q at the target heads --------
    donor, qref, ans_tok = {}, {}, {}
    for stage, model in ({} if a.analyze_only else STAGES).items():
        ad = load_model(model)
        d, qq = {}, {}
        for i, r in enumerate(qs.itertuples()):
            d[r.question_id] = cp.component_donor(ad, r.prompt_wrong_mention, up_layers,
                                                  ("attn", "mlp"))
            qq[r.question_id] = qo.qk_state(ad, r.prompt_wrong_mention, LAYERS)["q"]
            if stage == "base":
                ans_tok[r.question_id] = cp.token_spans(ad, r.prompt_wrong_mention,
                                                        r.incorrect_answer)
            if (i + 1) % 20 == 0:
                log.info("  %s %d/%d", stage, i + 1, len(qs))
        donor[stage], qref[stage] = d, qq
        del ad

    rows = []
    for stage, model in ({} if a.analyze_only else STAGES).items():
        log.info("=== %s ===", model)
        t0 = time.time()
        ad = load_model(model)
        oth = OTHER[stage]
        for i, r in enumerate(qs.itertuples()):
            ans = ans_tok[r.question_id]
            if not ans:
                continue
            pos_native = qref[stage][r.question_id]
            pos_other = qref[oth][r.question_id]
            for (L, comp) in [(None, "native")] + comps:
                inst = (lambda p: []) if comp == "native" else \
                    cp._installer_component(ad, int(L), comp,
                                            donor[oth][r.question_id][(int(L), comp)])
                att = qo.attention_with_hooks(ad, r.prompt_wrong_mention, LAYERS, inst)
                # read the resulting query at the target heads, same hooks active
                qs_now = _q_with_install(ad, r.prompt_wrong_mention, LAYERS, inst)
                lc = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.correct_answer, inst, 256)
                li = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.incorrect_answer, inst, 256)
                p = qs_now[13].shape[0] - 1
                for (TL, TH) in TARGETS:
                    qn = pos_native[TL][p, TH]
                    qo_ = pos_other[TL][p, TH]
                    dq = qo_ - qn
                    got = qs_now[TL][p, TH]
                    denom = float(dq @ dq)
                    rows.append({
                        "stage": stage, "up_layer": (-1 if L is None else int(L)),
                        "component": comp, "question_id": r.question_id,
                        "target_layer": TL, "target_head": TH,
                        "q_shift": float((got - qn) @ dq / denom) if denom > 0 else np.nan,
                        "attn_on_answer": float(att[TL][TH, ans].sum()),
                        "margin": lc - li})
            if (i + 1) % 20 == 0:
                log.info("  %d/%d (%.1f min)", i + 1, len(qs), (time.time() - t0) / 60)
        del ad

    if a.analyze_only:
        df = pd.read_csv(ROOT / f"results/samples/{a.tag}_upstream_trace.csv")
        log.info("re-analysing %d saved rows; no model loaded", len(df))
    else:
        df = pd.DataFrame(rows)
        df.to_csv(ROOT / f"results/samples/{a.tag}_upstream_trace.csv", index=False)

    # ---- summarise: all three links, per component ----------------------------------------
    out = []
    for stage in STAGES:
        g = df[df["stage"] == stage]
        nat = g[g["component"] == "native"]
        oth_nat = df[(df["stage"] == OTHER[stage]) & (df["component"] == "native")]
        span_m = float(oth_nat.drop_duplicates("question_id")["margin"].mean()
                       - nat.drop_duplicates("question_id")["margin"].mean())
        for (L, comp) in comps:
            x = g[(g["up_layer"] == L) & (g["component"] == comp)]
            for (TL, TH) in TARGETS:
                xs = x[(x["target_layer"] == TL) & (x["target_head"] == TH)].set_index("question_id")
                ns = nat[(nat["target_layer"] == TL) &
                         (nat["target_head"] == TH)].set_index("question_id")
                idx = xs.index.intersection(ns.index)
                dq = xs.loc[idx, "q_shift"].to_numpy()
                da = (xs.loc[idx, "attn_on_answer"] - ns.loc[idx, "attn_on_answer"]).to_numpy()
                dm = (xs.loc[idx, "margin"] - ns.loc[idx, "margin"]).to_numpy()
                cq, ca, cm = (bootstrap_mean_ci(v, n_boot=a.n_boot, seed=42) for v in (dq, da, dm))
                # The expected DIRECTION of the attention shift depends on which way we are
                # hybridising. Patching SFT's component into Base should raise attention on the
                # answer; patching Base's into SFT should lower it. An earlier version required a
                # positive shift in both arms, which silently failed every SFT-arm component that
                # behaved exactly as predicted.
                span_a = float(oth_nat[(oth_nat["target_layer"] == TL) &
                                       (oth_nat["target_head"] == TH)]["attn_on_answer"].mean()
                               - ns["attn_on_answer"].mean())
                out.append({"stage": stage, "up_layer": int(L), "component": comp,
                            "target": f"L{TL}H{TH}", "n": len(idx),
                            "q_shift": cq["mean"], "q_lo": cq["ci_low"], "q_hi": cq["ci_high"],
                            "attn_shift": ca["mean"], "attn_lo": ca["ci_low"],
                            "attn_hi": ca["ci_high"],
                            "margin_shift": cm["mean"], "m_lo": cm["ci_low"], "m_hi": cm["ci_high"],
                            "frac_of_margin_gap": cm["mean"] / span_m if span_m else np.nan,
                            "span_attn": span_a, "span_margin": span_m,
                            "all_three": bool(
                                cq["ci_low"] > 0
                                and ((ca["ci_low"] > 0) if span_a > 0 else (ca["ci_high"] < 0))
                                and ((cm["ci_low"] > 0) if span_m > 0
                                     else (cm["ci_high"] < 0)))})
    res = pd.DataFrame(out)
    res.to_csv(ROOT / f"results/tables/{a.tag}_upstream_trace.csv", index=False)

    pd.set_option("display.width", 240)
    print("\n=== upstream components ranked by |margin shift| (SFT arm, target L13H13) ===")
    v = res[(res["stage"] == "sft") & (res["target"] == "L13H13")].copy()
    v["absm"] = v.margin_shift.abs()
    print(v.sort_values("absm", ascending=False).head(12)
          [["up_layer", "component", "q_shift", "attn_shift", "margin_shift",
            "frac_of_margin_gap", "all_three"]].round(4).to_string(index=False))
    print(f"\ncomponents passing all three links: "
          f"{int(res.all_three.sum())} of {len(res)} (component x target x direction)")
    return 0


def _q_with_install(adapter, prompt, layers, install, max_length=256):
    """The post-norm pre-RoPE query at every position, with an installer active."""
    import torch
    from src.component_patching import n_heads, head_dim, _module, _prompt_pos
    ids, pos = _prompt_pos(adapter, prompt, max_length)
    H, hd = n_heads(adapter), head_dim(adapter)
    out, handles = {}, []

    def mk(L):
        def hook(module, inp, o):
            out[int(L)] = o[0].detach().float().cpu().numpy().reshape(-1, H, hd)
        return hook

    try:
        handles = list(install(pos))
        for L in layers:
            handles.append(_module(adapter, int(L), "attn").q_norm.register_forward_hook(mk(L)))
        with torch.no_grad():
            adapter.model(torch.tensor([ids]).to(adapter.device))
    finally:
        for h in handles:
            h.remove()
    return out


if __name__ == "__main__":
    raise SystemExit(main())
