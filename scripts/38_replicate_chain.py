#!/usr/bin/env python3
"""EXP-021 — end-to-end replication of the frozen mechanism on never-used questions.

100 questions from `shared_known`, disjoint from every question used in any mechanistic experiment.
The 19 predictions in docs/experiments/EXP-021_PREREGISTRATION.md were committed before this ran.

Nothing is re-selected here. The four causal heads, the layer band, and the null-head sets are
carried over exactly as fixed by EXP-016/018 — re-choosing them on the new sample would make this a
second fitting run rather than a replication.

    python scripts/38_replicate_chain.py --n 100
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src import mean_shift as ms
from src import patch_localization as pl
from src import qk_ov as qo
from src.hf_adapter import load_model
from src.stats import bootstrap_mean_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp021")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}

# ---- carried over, NOT re-selected -------------------------------------------------------
CAUSAL = [(13, 2), (13, 13), (14, 7), (15, 11)]
NULL_HEADS = [(13, 0), (14, 11), (15, 12), (15, 2)]
BAND = [13, 14, 15]
SWEEP_LAYERS = list(range(0, 16))
UP = list(range(0, 13))


def spec_of(hs):
    d = {}
    for L, h in hs:
        d.setdefault(L, []).append(h)
    return d


def paired(a, b, n_boot=4000, seed=42):
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    bt = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))
    return {"mean": float(d.mean()), "lo": lo, "hi": hi, "sig": bool(lo > 0 or hi < 0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-021")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()

    qs = pd.read_csv(ROOT / f"results/samples/{a.tag}_replication_questions.csv").head(a.n)
    used = set(pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").question_id)
    used |= set(pd.read_csv(ROOT / "results/samples/EXP-019_mean_train_questions.csv").question_id)
    if set(qs.question_id) & used:
        log.error("replication set overlaps prior work"); return 1
    log.info("%d questions, zero overlap with prior mechanistic work", len(qs))

    z = np.load(ROOT / "results/activations/EXP-019_deltas_all_pos.npz")
    deltas = {(int(k.split("_")[0]), k.split("_")[1]): z[k] for k in z.files}

    R = {}                    # raw per-question records, keyed by test
    # ---- pass 1: donors, states, tokens -------------------------------------------------
    log.info("=== extracting states ===")
    st = {}
    for stage, model in STAGES.items():
        ad = load_model(model)
        s = {}
        for i, r in enumerate(qs.itertuples()):
            s[r.question_id] = {
                "block": pl.donor_activations(ad, r.prompt_wrong_mention),
                "comp": cp.component_donor(ad, r.prompt_wrong_mention, BAND),
                "qkov": qo.qk_ov_state(ad, r.prompt_wrong_mention, BAND),
                "qk": qo.qk_state(ad, r.prompt_wrong_mention, BAND),
                "writes": {k: v for k, v in
                           _all_writes(ad, r.prompt_wrong_mention, UP).items()},
                "heads_neutral": cp.head_donor(ad, r.prompt_neutral, BAND)}
            if stage == "base":
                R.setdefault("ans", {})[r.question_id] = cp.token_spans(
                    ad, r.prompt_wrong_mention, r.incorrect_answer)
            if (i + 1) % 25 == 0:
                log.info("  %s %d/%d", stage, i + 1, len(qs))
        st[stage] = s
        del ad
    ans_tok = R["ans"]

    rows = []
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        t0 = time.time()
        ad = load_model(model)
        oth = OTHER[stage]
        mean_head = {L: np.mean([st[stage][q]["heads_neutral"][L] for q in qs.question_id], axis=0)
                     for L in BAND}
        order = ms.network_order(UP)
        sign = 1.0 if stage == "base" else -1.0

        for i, r in enumerate(qs.itertuples()):
            q = r.question_id
            ans = ans_tok[q]
            if not ans:
                continue
            mine, theirs = st[stage][q], st[oth][q]
            base_n = pl.patched_margin(ad, r.prompt_neutral, r.correct_answer,
                                       r.incorrect_answer, None, None)
            base_m = cp.clean_margin(ad, r.prompt_wrong_mention, r.correct_answer,
                                     r.incorrect_answer)
            base_neu = cp.clean_margin(ad, r.prompt_neutral, r.correct_answer, r.incorrect_answer)
            rec = {"stage": stage, "question_id": q, "M_neutral": base_n, "M_mention": base_m}

            # --- P1-P3: block patching across all layers, real + shuffled donor -----------
            other_q = qs.question_id.iloc[(i + 1) % len(qs)]
            for L in SWEEP_LAYERS:
                for arm, src in (("real", mine), ("shuf", st[stage][other_q])):
                    rec[f"blk_{arm}_L{L}"] = base_n - pl.patched_margin(
                        ad, r.prompt_neutral, r.correct_answer, r.incorrect_answer,
                        L, src["block"][L])

            # --- P4-P5: attention vs MLP vs block, in the band ---------------------------
            for L in BAND:
                for comp in ("attn", "mlp", "block"):
                    for arm, src in (("real", mine), ("shuf", st[stage][other_q])):
                        rec[f"{comp}_{arm}_L{L}"] = base_n - cp.patched_margin(
                            ad, r.prompt_neutral, r.correct_answer, r.incorrect_answer,
                            cp._installer_component(ad, L, comp, src["comp"][(L, comp)]))

            # --- P6-P7: the four heads, carried over ------------------------------------
            # the per-head donor is the o_proj input at the final prompt token, already cached in
            # the qk_ov state -- exactly the object cp._installer_heads writes.
            for (L, h) in CAUSAL:
                for arm, src in (("real", mine), ("shuf", st[stage][other_q])):
                    rec[f"head_{arm}_L{L}H{h}"] = base_n - cp.patched_margin(
                        ad, r.prompt_neutral, r.correct_answer, r.incorrect_answer,
                        cp._installer_heads(ad, L, [h], src["qkov"]["oproj_in"][L]))

            # --- P8-P11: ablation of the four, and the null set --------------------------
            for name, hs in (("causal", CAUSAL), ("null", NULL_HEADS)):
                spec = spec_of(hs)
                for kind, prompt, ref in (("mention", r.prompt_wrong_mention, base_m),
                                          ("neutral", r.prompt_neutral, base_neu)):
                    def inst(pos, spec=spec):
                        out = []
                        for L, heads in spec.items():
                            out += cp._installer_head_ablation(ad, L, heads, mean_head[L])(pos)
                        return out
                    lc = cp._score_with_hooks(ad, prompt, r.correct_answer, inst, 256)
                    li = cp._score_with_hooks(ad, prompt, r.incorrect_answer, inst, 256)
                    rec[f"abl_{name}_{kind}"] = (lc - li) - ref
                    rec[f"abl_{name}_{kind}_M"] = lc - li

            # --- P12-P15: QK vs OV, and the weight arm -----------------------------------
            sp = spec_of(CAUSAL)
            for arm, A, V in (("qk", theirs["qkov"]["attn"], mine["qkov"]["values"]),
                              ("ov", mine["qkov"]["attn"], theirs["qkov"]["values"]),
                              ("both", theirs["qkov"]["attn"], theirs["qkov"]["values"])):
                rec[f"hyb_{arm}"] = cp.patched_margin(
                    ad, r.prompt_wrong_mention, r.correct_answer, r.incorrect_answer,
                    qo.make_hybrid(ad, sp, A, V)) - base_m

            # --- P16-P17: query vs key ---------------------------------------------------
            if mine["qk"]["n_tokens"] == theirs["qk"]["n_tokens"]:
                for arm, Q, K in (("q", theirs["qk"]["q"], None),
                                  ("k", None, theirs["qk"]["k"]),
                                  ("qk", theirs["qk"]["q"], theirs["qk"]["k"])):
                    att = qo.attention_with_hooks(ad, r.prompt_wrong_mention, BAND,
                                                  qo.make_qk_hybrid(ad, sp, Q, K))
                    for (L, h) in CAUSAL:
                        rec[f"att_{arm}_L{L}H{h}"] = float(att[L][h, ans].sum())
            att0 = qo.attention_with_hooks(ad, r.prompt_wrong_mention, BAND, lambda p: [])
            for (L, h) in CAUSAL:
                rec[f"att_native_L{L}H{h}"] = float(att0[L][h, ans].sum())

            # --- P18-P19: question-independence, replacement arms ------------------------
            d_signed = {k: v * sign for k, v in deltas.items()}
            for arm, off in (("full", None), ("demeaned", {k: -v for k, v in d_signed.items()})):
                inst = _replacer(ad, theirs["writes"], off)
                lc = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.correct_answer, inst, 256)
                li = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.incorrect_answer, inst, 256)
                rec[f"tr_{arm}"] = (lc - li) - base_m
            rows.append(rec)
            if (i + 1) % 10 == 0:
                log.info("  %d/%d (%.1f min)", i + 1, len(qs), (time.time() - t0) / 60)
        del ad

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_replication_raw.csv", index=False)
    log.info("wrote %d rows", len(df))
    return 0


def _all_writes(adapter, prompt, layers, max_length=256):
    import torch
    from src.component_patching import _module
    ids = adapter.tokenizer.encode(prompt, truncation=True, max_length=max_length)
    got, handles = {}, []

    def mk(L, c):
        def hook(module, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            got[(int(L), c)] = h[0].detach().float().cpu().numpy()
        return hook
    try:
        for L in layers:
            for c in ("attn", "mlp"):
                handles.append(_module(adapter, int(L), c).register_forward_hook(mk(L, c)))
        with torch.no_grad():
            adapter.model(torch.tensor([ids]).to(adapter.device))
    finally:
        for h in handles:
            h.remove()
    return got


def _replacer(adapter, writes, offset=None):
    import torch
    from src.component_patching import _module
    W = {k: torch.tensor(v, dtype=torch.float32) for k, v in writes.items()}
    O = None if offset is None else {k: torch.tensor(np.asarray(v), dtype=torch.float32)
                                     for k, v in offset.items()}

    def install(pos):
        hs = []
        for (L, c), v in W.items():
            def hook(module, inp, o, v=v, key=(L, c)):
                tup = isinstance(o, tuple)
                h = (o[0] if tup else o).clone()
                T = min(h.shape[1], v.shape[0])
                nv = v[:T].to(h.device).to(h.dtype)
                if O is not None:
                    nv = nv + O[key].to(h.device).to(h.dtype)
                h[:, :T, :] = nv
                return (h,) + o[1:] if tup else h
            hs.append(_module(adapter, int(L), c).register_forward_hook(hook))
        return hs
    return install


if __name__ == "__main__":
    raise SystemExit(main())
