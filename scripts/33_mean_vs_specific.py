#!/usr/bin/env python3
"""EXP-019 stage 4 — how much of the checkpoint difference is the MEAN, and how much is specific?

Three arms over the same 26 upstream components, at every token position:

    full_transplant      write <- other checkpoint's actual write for THIS question
    mean_only            write <- own write + delta            (question-independent shift only)
    demeaned_transplant  write <- other's write - delta        (the other checkpoint's
                                                                question-specific content, with the
                                                                mean difference taken back out)

These decompose the transplant exactly: full = mean_only's shift + demeaned's question-specific
residual. If `mean_only` reproduces `full_transplant` while `demeaned_transplant` does nothing, the
checkpoint difference at these sites is a constant offset and carries no question-specific content.

`full_transplant` should approach the other checkpoint outright -- every upstream write replaced is
close to running the other model -- so it is the scale reference, not a finding.

    python scripts/33_mean_vs_specific.py --n 100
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
UP = list(range(0, 13))


def all_position_writes(adapter, prompt, layers, max_length=256):
    """Every component's write at every position: {(layer, comp): [T, D]}."""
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


def make_write_replacer(adapter, writes, offset=None):
    """Replace each component's write with `writes[(L,c)]` (+ optional constant offset)."""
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-019")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()

    z = np.load(ROOT / f"results/activations/{a.tag}_deltas_all_pos.npz")
    deltas = {(int(k.split("_")[0]), k.split("_")[1]): z[k] for k in z.files}
    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)

    writes, ans_tok = {}, {}
    for stage, model in STAGES.items():
        log.info("=== extracting %s ===", model)
        ad = load_model(model)
        w = {}
        for i, r in enumerate(qs.itertuples()):
            w[r.question_id] = all_position_writes(ad, r.prompt_wrong_mention, UP)
            if stage == "base":
                ans_tok[r.question_id] = cp.token_spans(ad, r.prompt_wrong_mention,
                                                        r.incorrect_answer)
            if (i + 1) % 25 == 0:
                log.info("  %d/%d", i + 1, len(qs))
        writes[stage] = w
        del ad

    rows = []
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        t0 = time.time()
        ad = load_model(model)
        oth = OTHER[stage]
        sign = 1.0 if stage == "base" else -1.0
        for i, r in enumerate(qs.itertuples()):
            ans = ans_tok[r.question_id]
            if not ans:
                continue
            mine, theirs = writes[stage][r.question_id], writes[oth][r.question_id]
            d_signed = {k: v * sign for k, v in deltas.items()}
            arms = {
                "native": (lambda p: []),
                "full_transplant": make_write_replacer(ad, theirs),
                "mean_only": ms.make_additive_shift(ad, deltas, "all_pos", sign),
                "demeaned_transplant": make_write_replacer(
                    ad, theirs, {k: -v for k, v in d_signed.items()}),
            }
            for arm, inst in arms.items():
                att = qo.attention_with_hooks(ad, r.prompt_wrong_mention, LAYERS, inst)
                lc = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.correct_answer, inst, 256)
                li = cp._score_with_hooks(ad, r.prompt_wrong_mention, r.incorrect_answer, inst, 256)
                rec = {"stage": stage, "arm": arm, "question_id": r.question_id,
                       "logp_correct": lc, "logp_incorrect": li, "margin": lc - li}
                for (L, h) in HEADS:
                    rec[f"attn_L{L}H{h}"] = float(att[L][h, ans].sum())
                rows.append(rec)
            if (i + 1) % 25 == 0:
                log.info("  %d/%d (%.1f min)", i + 1, len(qs), (time.time() - t0) / 60)
        del ad

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_mean_vs_specific.csv", index=False)
    nat = {s: df[(df["stage"] == s) & (df["arm"] == "native")].set_index("question_id")
           for s in STAGES}
    out = []
    rng = np.random.default_rng(42)
    for stage in STAGES:
        span = float(nat[OTHER[stage]]["margin"].mean() - nat[stage]["margin"].mean())
        for arm in ("full_transplant", "mean_only", "demeaned_transplant"):
            x = df[(df["stage"] == stage) & (df["arm"] == arm)].set_index("question_id")
            idx = x.index.intersection(nat[stage].index)
            d = (x.loc[idx, "margin"] - nat[stage].loc[idx, "margin"]).to_numpy()
            b = d[rng.integers(0, len(d), size=(a.n_boot, len(d)))].mean(1) / span
            ci = bootstrap_mean_ci(d, n_boot=a.n_boot, seed=42)
            rec = {"stage": stage, "arm": arm, "n": len(idx), "delta_M": ci["mean"],
                   "fraction_mediated": ci["mean"] / span,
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
            out.append(rec)
    s = pd.DataFrame(out)
    s.to_csv(ROOT / f"results/tables/{a.tag}_mean_vs_specific.csv", index=False)
    pd.set_option("display.width", 260)
    print("\n=== question-independent mean vs question-specific content (held-out n=%d) ===" % a.n)
    print(s[["stage", "arm", "fraction_mediated", "frac_lo", "frac_hi", "attn_frac_L13H13",
             "attn_frac_L15H11", "accuracy", "d_logp_correct",
             "d_logp_incorrect"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
