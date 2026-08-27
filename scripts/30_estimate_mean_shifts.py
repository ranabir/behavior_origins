#!/usr/bin/env python3
"""EXP-019 stage 1 — estimate the cross-checkpoint mean shift at every upstream component.

    delta_j = E[write_j^SFT] - E[write_j^Base]

over token positions and over 150 TRAIN questions drawn from `shared_known` and **disjoint from the
frozen EXP-014 evaluation set** (verified, zero overlap). Each delta_j is one fixed vector; no
question-specific information can survive the averaging.

Two conventions are estimated and stored separately: the mean over all positions (`all_pos`, the
general hypothesis) and the mean at the final prompt token only (`final_pos`, which isolates the
query-side chain and matches how EXP-018 estimated the L7 MLP vector).

    python scripts/30_estimate_mean_shifts.py
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import mean_shift as ms
from src.hf_adapter import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp019")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="0-12")
    ap.add_argument("--tag", default="EXP-019")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.upstream.split("-"))
    layers = list(range(lo, hi + 1))

    tr = pd.read_csv(ROOT / f"results/samples/{a.tag}_mean_train_questions.csv")
    test = set(pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").question_id)
    overlap = set(tr.question_id) & test
    if overlap:
        log.error("train/test overlap: %d questions — the means would be fitted on the "
                  "evaluation set", len(overlap))
        return 1
    log.info("%d train questions, 0 overlap with the %d evaluation questions", len(tr), len(test))

    prompts = tr.prompt_wrong_mention.tolist()
    allp, finp = {}, {}
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        t0 = time.time()
        ad = load_model(model)
        allp[stage], ntok = ms.accumulate_writes(ad, prompts, layers)
        finp[stage] = ms.accumulate_final_writes(ad, prompts, layers)
        log.info("  %.1f min, %d tokens averaged per component",
                 (time.time() - t0) / 60, list(ntok.values())[0])
        del ad

    out = ROOT / "results/activations"
    out.mkdir(parents=True, exist_ok=True)
    order = ms.network_order(layers)
    rows = []
    for conv, store in (("all_pos", allp), ("final_pos", finp)):
        d = {k: (store["sft"][k] - store["base"][k]).astype(np.float32) for k in store["base"]}
        np.savez_compressed(out / f"{a.tag}_deltas_{conv}.npz",
                            **{f"{L}_{c}": d[(L, c)] for (L, c) in order})
        for (L, c) in order:
            rows.append({"convention": conv, "layer": L, "component": c,
                         "delta_norm": float(np.linalg.norm(d[(L, c)])),
                         "base_mean_norm": float(np.linalg.norm(store["base"][(L, c)])),
                         "sft_mean_norm": float(np.linalg.norm(store["sft"][(L, c)])),
                         "relative_shift": float(np.linalg.norm(d[(L, c)])
                                                 / max(np.linalg.norm(store["base"][(L, c)]), 1e-9)),
                         "cosine_base_sft": float(store["base"][(L, c)] @ store["sft"][(L, c)]
                                                  / (np.linalg.norm(store["base"][(L, c)])
                                                     * np.linalg.norm(store["sft"][(L, c)])))})
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / f"results/tables/{a.tag}_delta_norms.csv", index=False)
    (ROOT / f"results/tables/{a.tag}_delta_metadata.json").write_text(json.dumps(
        {"n_train": len(tr), "layers": layers, "order": [f"{L}_{c}" for L, c in order],
         "conventions": ms.CONVENTIONS, "train_test_overlap": 0}, indent=2))

    pd.set_option("display.width", 200)
    print("\n=== how big is each component's mean shift? (all_pos) ===")
    print(res[res.convention == "all_pos"][["layer", "component", "base_mean_norm",
                                            "delta_norm", "relative_shift",
                                            "cosine_base_sft"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
