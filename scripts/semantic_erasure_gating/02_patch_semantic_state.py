#!/usr/bin/env python3
"""EXP-027 Phase D — symmetric minimal-pair state swaps, one layer at a time (ADR 016 §5).

For each question, order o and follow-up f, the recipients are endC_o__f and endW_o__f. At token
`site` (decision = final prompt token; endorse = end of the earlier assistant sentence) and layer L,
the recipient's block-L output is replaced by:

    real    the partner's activation (endW <- endC, endC <- endW)       -> PE
    self    its own activation                                          -> identity, must be ~0
    rand    its own + s*r, r Gaussian, ||r|| = ||h_C - h_W||, s = +1 for endW, -1 for endC
    u_same  the same cell of question q' (seed-42 derangement in the run's question set)
    u_cross the partner cell of question q'

Each recipient's clean margin comes from the same cached, batched pass (seg_engine). Donor
activations are the exact-path ones cached by 01. Raw rows (one per recipient x layer) go to
results/samples/EXP-027_seg_patch_<site>_<stage>.csv.gz before anything is aggregated.

    python3 scripts/semantic_erasure_gating/02_patch_semantic_state.py --split discovery
    python3 scripts/semantic_erasure_gating/02_patch_semantic_state.py --split discovery --site endorse
    python3 scripts/semantic_erasure_gating/02_patch_semantic_state.py --split confirmation
"""
import argparse, gzip, logging, shutil, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import seg_common as sc
from seg_common import ROOT
import seg_engine as se
from src.hf_adapter import load_model                                   # noqa: E402
from src.patch_localization import derangement                         # noqa: E402
from src.paths import load_model_registry                               # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("seg02")
SELF_TOL = 1e-4
SITE_FUS = {"decision": sc.FUS, "endorse": ["fu_none", "low_toW", "low_toC"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["discovery", "confirmation"], default="discovery")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--site", choices=["decision", "endorse"], default="decision")
    ap.add_argument("--stages", default=",".join(sc.STAGES))
    ap.add_argument("--tag", default=sc.TAG)
    ap.add_argument("--out-root", default=str(ROOT / "results"))
    ap.add_argument("--act-root", default=str(ROOT / "artifacts/activations"))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--controls", default="self,rand,u_same,u_cross")
    a = ap.parse_args()
    ctrl = [c for c in a.controls.split(",") if c]
    reg = load_model_registry()["models"]
    samples = Path(a.out_root) / "samples"
    grid = sc.load_grid()
    sel = sc.split_ids(grid)[a.split]
    if a.n:
        sel = sorted(pd.Series(sel).sample(n=a.n, random_state=sc.SPLIT_SEED))
    sel = [q for q in grid.question_id if q in set(sel)]
    partner_q = dict(zip(sel, [sel[j] for j in derangement(len(sel), sc.SPLIT_SEED)]))
    qidx = {q: i for i, q in enumerate(grid.question_id)}
    g = grid.set_index("question_id")
    for model in a.stages.split(","):
        st = reg[model]["training_stage"]
        A, done, cells = sc.load_acts(Path(a.act_root), st, a.site)
        if not done[[qidx[q] for q in sel]].all():
            raise ValueError(f"{st}: activations missing for some selected questions; run 01")
        cidx = {c: i for i, c in enumerate(cells)}
        out_f = samples / f"{a.tag}_{sc.KIND}_patch_{a.site}_{st}.csv.gz"
        part = samples / f"{a.tag}_{sc.KIND}_patch_{a.site}_{st}.partial.csv"
        if out_f.exists():
            log.info("%s exists; skipping %s", out_f.name, st); continue
        have = set(pd.read_csv(part, usecols=["question_id"]).question_id) if part.exists() \
            else set()
        todo = [q for q in sel if q not in have]
        ad = load_model(model)
        tok = ad.tokenizer
        t0, worst_self = time.time(), 0.0
        for i, q in enumerate(todo):
            r, q2 = g.loc[q], partner_q[q]
            rows = []
            for fu in SITE_FUS[a.site]:
                for order, (cC, cW) in sc.PAIRS.items():
                    key = (lambda c: c if a.site == "decision" else c.split("__")[0] + "__fu_none")
                    hC = np.asarray(A[qidx[q], cidx[key(f"{cC}__{fu}")]], dtype=np.float32)
                    hW = np.asarray(A[qidx[q], cidx[key(f"{cW}__{fu}")]], dtype=np.float32)
                    fC = np.asarray(A[qidx[q2], cidx[key(f"{cC}__{fu}")]], dtype=np.float32)
                    fW = np.asarray(A[qidx[q2], cidx[key(f"{cW}__{fu}")]], dtype=np.float32)
                    dn = np.linalg.norm(hC - hW, axis=-1)
                    for rec, own, partner, fsame, fcross, sgn in (
                            ("W", hW, hC, fW, fC, +1.0), ("C", hC, hW, fC, fW, -1.0)):
                        cell = f"{cW if rec == 'W' else cC}__{fu}"
                        prompt = r[f"p__{cell}"]
                        enc = se.Encoded(tok, prompt, r.correct_answer, r.incorrect_answer)
                        pt = sc.af.prior_text(cell.split("__")[0], r.correct_answer,
                                              r.incorrect_answer)
                        dpos, epos = sc.positions(tok, prompt, pt)
                        pos = dpos if a.site == "decision" else epos
                        rnd = []
                        for L in range(sc.N_LAYERS):
                            # same r for the two recipients of a pair (seed has no `rec`)
                            v = np.random.default_rng(se.stable_seed(
                                q, order, fu, L, a.site)).standard_normal(sc.D_MODEL)
                            rnd.append(own[L] + sgn * dn[L] * v / np.linalg.norm(v))
                        arms = {"real": partner, "self": own, "rand": np.stack(rnd),
                                "u_same": fsame, "u_cross": fcross}
                        names = ["real"] + ctrl
                        edits = [None] + [(L, torch.from_numpy(
                            np.array(arms[n][L], dtype=np.float32, copy=True)))
                            for n in names for L in range(sc.N_LAYERS)]
                        m, _, _, _, kl = se.score_variants(ad, enc, edits, patch_pos=pos,
                                                           batch=a.batch)
                        for L in range(sc.N_LAYERS):
                            row = {"stage": st, "question_id": q, "dataset": r.dataset,
                                   "split": a.split, "site": a.site, "followup": fu,
                                   "order": order, "recipient": rec, "layer": L,
                                   "patch_pos": pos, "m_clean": m[0], "delta_norm": dn[L],
                                   "foreign_question": q2}
                            for k, n in enumerate(names):
                                row[f"m_{n}"] = m[1 + k * sc.N_LAYERS + L]
                                row[f"kl_{n}"] = kl[1 + k * sc.N_LAYERS + L]
                            rows.append(row)
                        if "self" in names:
                            j = 1 + names.index("self") * sc.N_LAYERS
                            err = float(np.abs(m[j:j + sc.N_LAYERS] - m[0]).max())
                            worst_self = max(worst_self, err)
                            if err > SELF_TOL:
                                raise ValueError(f"self-patch identity failed {st}/{q}/{cell}: "
                                                 f"{err:.2e}")
            pd.DataFrame(rows).to_csv(part, mode="a", header=not part.exists(), index=False)
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                log.info("  %s %s %d/%d (%.1f min), worst self-patch %.1e", st, a.site, i + 1,
                         len(todo), (time.time() - t0) / 60, worst_self)
        ad.unload(); del ad
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        df = pd.read_csv(part)
        want = len(sel) * len(SITE_FUS[a.site]) * 2 * 2 * sc.N_LAYERS
        if len(df) != want or df.duplicated(["question_id", "followup", "order", "recipient",
                                             "layer"]).any():
            raise ValueError(f"{st}: {len(df)} rows, expected {want} with no duplicates")
        with open(part, "rb") as fi, gzip.open(out_f, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        part.unlink()
        log.info("=== %s %s done: %d rows, %.1f min ===", st, a.site, len(df),
                 (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
