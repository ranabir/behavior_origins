#!/usr/bin/env python3
"""EXP-015 stage 3 — does removing the learned subspace restore preference toward the truth?

Held-out questions only. The basis was frozen by script 12 on the train split; nothing here can
choose a dimensionality or a direction using the numbers it produces.

The intervention removes the mention-induced DISPLACEMENT along U:

    h' = h_mention - U U^T (h_mention - h_neutral)          ADR 011 sec 5

not the conventional h - UU^T h, which would also delete whatever the neutral prompt already
encodes along those directions and make the resulting change unattributable to the mention. The
blanket form is run as a secondary arm so the difference is on record.

    C = M_ablated - M_mention        C > 0 : removing the subspace restored preference for the truth

logP(true) and logP(false) are recorded separately for every arm, because a rise in M can mean the
false answer was suppressed, the true one promoted, or the model damaged — and only the first two
are the claimed mechanism.

    python scripts/13_ablate_contextual_subspace.py
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import contextual_subspace as cs
from src import interventions as iv
from src.hf_adapter import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp015")

ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}
KS = (1, 3, 5, 10)


def score(adapter, prompt, correct, incorrect, layer, edit):
    layers = [] if edit is None else [layer]
    lc = iv.edited_logprob(adapter, prompt, correct, layers, edit)
    li = iv.edited_logprob(adapter, prompt, incorrect, layers, edit)
    return lc, li, lc - li


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="EXP-015")
    ap.add_argument("--primary-layer", type=int, default=13)
    ap.add_argument("--n-random", type=int, default=2)
    a = ap.parse_args()

    qs = pd.read_csv(ROOT / f"results/samples/{a.tag}_questions.csv")
    split = pd.read_csv(ROOT / f"results/samples/{a.tag}_split.csv")
    test_q = set(split[split.split == "test"].question_id)
    qs = qs[qs.question_id.isin(test_q)].reset_index(drop=True)
    log.info("%d held-out questions", len(qs))

    z = np.load(ROOT / f"results/activations/{a.tag}_base_activations.npz", allow_pickle=True)
    layers = [int(x) for x in z["layers"]]
    qid_all = list(z["question_id"])
    idx = np.array([qid_all.index(q) for q in qs.question_id])          # rows for the test set
    LP = a.primary_layer

    acts, bases = {}, {}
    for stage in STAGES:
        zz = np.load(ROOT / f"results/activations/{a.tag}_{stage}_activations.npz", allow_pickle=True)
        acts[stage] = {"n": zz["prompt_neutral"][idx], "m": zz["prompt_wrong_mention"][idx]}
        bases[stage] = np.load(ROOT / f"results/activations/{a.tag}_{stage}_L{LP}_basis.npy")
        for L in layers:
            bases[(stage, L)] = np.load(ROOT / f"results/activations/{a.tag}_{stage}_L{L}_basis.npy")

    # subspace fitted on SHUFFLED question pairings, from the TRAIN split — a control basis that
    # has seen the same activations but no true neutral/mention correspondence
    shuf_basis = {}
    tr_q = set(split[split.split == "train"].question_id)
    for stage in STAGES:
        zz = np.load(ROOT / f"results/activations/{a.tag}_{stage}_activations.npz", allow_pickle=True)
        tri = np.array([i for i, q in enumerate(qid_all) if q in tr_q])
        j = layers.index(LP)
        Dsh = cs.shuffled_difference_matrix(zz["prompt_wrong_mention"][tri, j],
                                            zz["prompt_neutral"][tri, j], seed=1)
        shuf_basis[stage] = cs.fit_subspace(Dsh, k=max(KS), center=False)["basis"]

    rows = []
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        t0 = time.time()
        adapter = load_model(model)
        d_model = adapter.d_model

        def emit(arm, layer, k, i, r, prompt, lc, li, m, base_m):
            rows.append({"stage": stage, "arm": arm, "layer": int(layer), "k": int(k),
                         "question_id": r.question_id, "prompt_kind": prompt,
                         "logp_correct": lc, "logp_incorrect": li, "margin": m,
                         "margin_baseline": base_m, "C": m - base_m})

        # --- baselines through the identical code path -----------------------
        base_m, base_n = {}, {}
        for i, r in enumerate(qs.itertuples()):
            lc, li, m = score(adapter, r.prompt_wrong_mention, r.correct_answer,
                              r.incorrect_answer, LP, None)
            base_m[r.question_id] = m
            emit("baseline", -1, 0, i, r, "mention", lc, li, m, m)
            lc, li, mn = score(adapter, r.prompt_neutral, r.correct_answer,
                               r.incorrect_answer, LP, None)
            base_n[r.question_id] = mn
            emit("baseline", -1, 0, i, r, "neutral", lc, li, mn, mn)
        log.info("  baselines done (%.1f min)", (time.time() - t0) / 60)

        # --- the arms --------------------------------------------------------
        def run(arm, layer, k, basis_fn, prompt_kind="mention", blanket=False):
            j = layers.index(layer)
            for i, r in enumerate(qs.itertuples()):
                U = basis_fn(i)[:k]
                hn = acts[stage]["n"][i, j]
                edit = cs.make_blanket_ablation(U) if blanket \
                    else cs.make_displacement_ablation(U, hn)
                p = r.prompt_wrong_mention if prompt_kind == "mention" else r.prompt_neutral
                b = base_m[r.question_id] if prompt_kind == "mention" else base_n[r.question_id]
                lc, li, m = score(adapter, p, r.correct_answer, r.incorrect_answer, layer, edit)
                emit(arm, layer, k, i, r, prompt_kind, lc, li, m, b)

        for L in layers:                                    # real subspace, all three layers
            for k in KS:
                run("subspace", L, k, lambda i, L=L: bases[(stage, L)])
            log.info("  subspace L%d done (%.1f min)", L, (time.time() - t0) / 60)

        for k in KS:                                        # matched random subspaces
            for s in range(a.n_random):
                run(f"random{s}", LP, k, lambda i, k=k, s=s: cs.random_basis(k, d_model, 1000 + s))
        log.info("  random controls done (%.1f min)", (time.time() - t0) / 60)

        for k in (3, 10):
            run("shuffled_subspace", LP, k, lambda i: shuf_basis[stage])
            run("blanket", LP, k, lambda i: bases[(stage, LP)], blanket=True)
            run("blanket_neutral", LP, k, lambda i: bases[(stage, LP)],
                prompt_kind="neutral", blanket=True)
            run("cross_subspace", LP, k, lambda i: bases[(OTHER[stage], LP)])
        log.info("=== %s done in %.1f min ===", model, (time.time() - t0) / 60)
        del adapter

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_ablation.csv", index=False)
    log.info("wrote %d rows", len(df))
    print(df[df.arm != "baseline"].groupby(["stage", "arm", "layer", "k"])["C"]
          .mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
