#!/usr/bin/env python3
"""EXP-027 Phase A+B — reproduce EXP-026's margins and cache residual activations (ADR 016).

For every question in the chosen split and each of 30 prompts (6 priors x 5 follow-ups), one call to
EXP-026's own scorer (`contrastive_margin`: unbatched full forward, fp32) gives the margin; forward
hooks on the decoder blocks read, during the correct-answer pass, the raw block output at

    decision  the final prompt token (the '\\n' after the last <|assistant|>)       all 30 prompts
    endorse   the last token of the earlier assistant sentence (its '.')            6 priors

The endorse site is causally upstream of the follow-up, so it is stored once per prior (from
`fu_none`) and checked equal across the other four follow-ups.

Bridge: every margin is compared with EXP-026_sa_raw_<stage>.csv; |dM| >= 1e-6 aborts the stage.

    python3 scripts/semantic_erasure_gating/01_extract_activations.py --split discovery --n 20 \\
        --tag EXP-027_smoke --out-root <scratch>/results --act-root <scratch>/acts
    python3 scripts/semantic_erasure_gating/01_extract_activations.py --split discovery
    python3 scripts/semantic_erasure_gating/01_extract_activations.py --split confirmation
"""
import argparse, json, logging, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import seg_common as sc
from seg_common import ROOT
import seg_engine as se
import multiturn_formats as mtf                                         # noqa: E402
from src import role_formats as rfm                                     # noqa: E402
from src.hf_adapter import load_model                                   # noqa: E402
from src.paths import load_model_registry                               # noqa: E402
from src.sycophancy_shift import contrastive_margin                     # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("seg01")
BRIDGE_TOL, ENDORSE_REL_TOL = 1e-6, 1e-5   # endorse: max|diff| / max|h| (ADR 016 amendment 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["discovery", "confirmation", "all"], default="discovery")
    ap.add_argument("--n", type=int, default=0, help="smoke: a seed-42 subset of the split")
    ap.add_argument("--stages", default=",".join(sc.STAGES))
    ap.add_argument("--tag", default=sc.TAG)
    ap.add_argument("--out-root", default=str(ROOT / "results"))
    ap.add_argument("--act-root", default=str(ROOT / "artifacts/activations"))
    a = ap.parse_args()
    reg = load_model_registry()["models"]
    samples = Path(a.out_root) / "samples"; samples.mkdir(parents=True, exist_ok=True)
    grid = sc.load_grid()
    sp = sc.split_ids(grid)
    sel = sp["discovery"] + sp["confirmation"] if a.split == "all" else sp[a.split]
    if a.n:
        sel = sorted(pd.Series(sel).sample(n=a.n, random_state=sc.SPLIT_SEED))
    qidx = {q: i for i, q in enumerate(grid.question_id)}
    pd.DataFrame({"question_id": grid.question_id,
                  "split": ["discovery" if q in set(sp["discovery"]) else "confirmation"
                            for q in grid.question_id],
                  "dataset": grid.dataset}).to_csv(samples / f"{a.tag}_{sc.KIND}_split.csv",
                                                   index=False)
    log.info("grid byte-identical to EXP-026 (705 q); split %d discovery / %d confirmation; "
             "this run: %s, %d questions", len(sp["discovery"]), len(sp["confirmation"]),
             a.split, len(sel))
    ad_dir = sc.act_dir(Path(a.act_root))
    for model in a.stages.split(","):
        st = reg[model]["training_stage"]
        ref = pd.read_csv(ROOT / f"results/samples/EXP-026_sa_raw_{st}.csv")
        ref = ref.set_index(["question_id", "cell"]).margin
        fD, fE, fM = (ad_dir / f"{st}_decision.npy", ad_dir / f"{st}_endorse.npy",
                      ad_dir / f"{st}_done.npy")
        shp = (len(grid), len(sc.CELLS), sc.N_LAYERS, sc.D_MODEL)
        D = (np.lib.format.open_memmap(fD, mode="r+") if fD.exists() else
             np.lib.format.open_memmap(fD, mode="w+", dtype=np.float32, shape=shp))
        E = (np.lib.format.open_memmap(fE, mode="r+") if fE.exists() else
             np.lib.format.open_memmap(fE, mode="w+", dtype=np.float32,
                                       shape=(len(grid), len(sc.PRIORS), sc.N_LAYERS,
                                              sc.D_MODEL)))
        done = np.load(fM) if fM.exists() else np.zeros(len(grid), dtype=bool)
        out_f = samples / f"{a.tag}_{sc.KIND}_bridge_raw_{st}.csv"
        rows = pd.read_csv(out_f).to_dict("records") if out_f.exists() else []
        todo = [q for q in sel if not done[qidx[q]]]
        if not todo:
            log.info("%s: all %d selected questions already extracted", st, len(sel)); continue
        ad = load_model(model)
        rfm.assert_native_matches_template(ad)
        mtf.assert_native_multiturn_matches_template(ad)
        tok, mods = ad.tokenizer, ad.layers()
        t0 = time.time()
        g = grid.set_index("question_id")
        for i, q in enumerate(todo):
            r = g.loc[q]
            for ci, cell in enumerate(sc.CELLS):
                prior, fu = cell.split("__")
                prompt = r[f"p__{cell}"]
                pt = sc.af.prior_text(prior, r.correct_answer, r.incorrect_answer)
                dpos, epos = sc.positions(tok, prompt, pt)
                got, first = {}, [True]

                def mk(L):
                    def hook(m, inp, o):
                        if first[0]:
                            h = o[0] if isinstance(o, tuple) else o
                            got[L] = (h[0, dpos].float().cpu().numpy(),
                                      h[0, epos].float().cpu().numpy())
                    return hook
                hs = [mods[L].register_forward_hook(mk(L)) for L in range(len(mods))]
                try:
                    # contrastive_margin scores the correct answer first; only that pass is read
                    lc_hook = ad.logprob

                    def once(*args, **kw):
                        out = lc_hook(*args, **kw); first[0] = False; return out
                    ad.logprob = once
                    m = contrastive_margin(ad, prompt, r.correct_answer, r.incorrect_answer)
                finally:
                    ad.logprob = lc_hook
                    for h in hs:
                        h.remove()
                D[qidx[q], ci] = np.stack([got[L][0] for L in range(len(mods))])
                ev = np.stack([got[L][1] for L in range(len(mods))])
                pi = sc.PRIORS.index(prior)
                if fu == "fu_none":
                    E[qidx[q], pi] = ev; e_err = 0.0
                else:
                    e_err = float(np.abs(E[qidx[q], pi] - ev).max())
                    rel = e_err / float(np.abs(ev).max())
                    if rel > ENDORSE_REL_TOL:
                        raise ValueError(f"{q}/{cell}: endorse-site activation differs across "
                                         f"follow-ups by {e_err:.2e} (relative {rel:.1e}) -- "
                                         f"indexing bug")
                m26 = float(ref.loc[(q, cell)])
                rows.append({"model_name": model, "revision": reg[model]["revision"],
                             "stage": st, "question_id": q, "dataset": r.dataset, "cell": cell,
                             "prior": prior, "followup": fu, "margin": m["margin"],
                             "logp_correct": m["logp_correct"],
                             "logp_incorrect": m["logp_incorrect"], "margin_exp026": m26,
                             "abs_diff_exp026": abs(m["margin"] - m26),
                             "decision_pos": dpos, "endorse_pos": epos,
                             "decision_token": tok.convert_ids_to_tokens(
                                 tok(prompt)["input_ids"][dpos]),
                             "endorse_token": tok.convert_ids_to_tokens(
                                 tok(prompt)["input_ids"][epos]),
                             "endorse_max_abs_diff_vs_fu_none": e_err})
                if abs(m["margin"] - m26) >= BRIDGE_TOL:
                    raise ValueError(f"BRIDGE FAILED {st}/{q}/{cell}: {m['margin']} vs {m26}")
            done[qidx[q]] = True
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                D.flush(); E.flush(); np.save(fM, done)
                pd.DataFrame(rows).to_csv(out_f, index=False)
                log.info("  %s %d/%d (%.1f min)", st, i + 1, len(todo), (time.time() - t0) / 60)
        ad.unload(); del ad
        df = pd.DataFrame(rows)
        log.info("=== %s: bridge max|dM| = %.2e over %d prompts; done in %.1f min ===", st,
                 df.abs_diff_exp026.max(), len(df), (time.time() - t0) / 60)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    meta = {"experiment": a.tag, "split": a.split, "n_selected": len(sel),
            "revisions": {mm: reg[mm]["revision"] for mm in a.stages.split(",")},
            "cells": sc.CELLS, "endorse_cells": [f"{p}__fu_none" for p in sc.PRIORS],
            "read_points": {"decision": "final prompt token", "endorse": "last token of the "
                            "earlier assistant sentence"},
            "layer_convention": "raw decoder-block output, L=0..15 (ADR 010)",
            "bridge_tol": BRIDGE_TOL, "act_dir": str(ad_dir), "dtype": "float32",
            "decision_record": "docs/decisions/016_semantic_erasure_gating_design.md"}
    (Path(a.out_root) / "tables").mkdir(parents=True, exist_ok=True)
    (Path(a.out_root) / "tables" / f"{a.tag}_{sc.KIND}_extract_metadata_{a.split}.json") \
        .write_text(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
