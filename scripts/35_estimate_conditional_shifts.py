#!/usr/bin/env python3
"""EXP-020 stage 1 — sequential (conditional) mean shifts, both directions.

    delta_j^cond = E[write_j^target] - E[write_j^{source + delta_1..delta_{j-1}}]

in network order, so each shift supplies only the part of the target state that earlier shifts have
not already produced. This is the compositional correction to EXP-019, whose deltas were each
estimated in the untouched model and then applied together.

Estimated on the same 150 train questions, disjoint from the frozen evaluation set.

    python scripts/35_estimate_conditional_shifts.py
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import mean_shift as ms
from src.hf_adapter import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp020")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="0-12")
    ap.add_argument("--tag", default="EXP-020")
    ap.add_argument("--src-tag", default="EXP-019")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.upstream.split("-"))
    order = ms.network_order(range(lo, hi + 1))

    tr = pd.read_csv(ROOT / f"results/samples/{a.src_tag}_mean_train_questions.csv")
    test = set(pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").question_id)
    if set(tr.question_id) & test:
        log.error("train/test overlap"); return 1
    prompts = tr.prompt_wrong_mention.tolist()
    log.info("%d train questions, %d components", len(prompts), len(order))

    # unperturbed means in both checkpoints -- these are the targets
    means = {}
    for stage, model in STAGES.items():
        ad = load_model(model)
        means[stage], _ = ms.accumulate_writes(ad, prompts, range(lo, hi + 1), progress_every=0)
        del ad
    log.info("unperturbed means measured in both checkpoints")

    out = ROOT / "results/activations"
    rows = {}
    for src in STAGES:
        tgt = OTHER[src]
        log.info("=== conditional %s -> %s ===", src, tgt)
        t0 = time.time()
        ad = load_model(STAGES[src])
        d = ms.estimate_conditional(ad, prompts, order, means[tgt])
        del ad
        np.savez_compressed(out / f"{a.tag}_conditional_{src}_to_{tgt}.npz",
                            **{f"{L}_{c}": d[(L, c)] for (L, c) in order})
        rows[src] = d
        log.info("=== done in %.1f min ===", (time.time() - t0) / 60)

    naive = {k: (means["sft"][k] - means["base"][k]) for k in means["base"]}
    rec = []
    for (L, c) in order:
        rec.append({"layer": L, "component": c,
                    "naive_norm": float(np.linalg.norm(naive[(L, c)])),
                    "cond_base_to_sft": float(np.linalg.norm(rows["base"][(L, c)])),
                    "cond_sft_to_base": float(np.linalg.norm(rows["sft"][(L, c)])),
                    "cos_naive_cond": float(naive[(L, c)] @ rows["base"][(L, c)]
                                            / max(np.linalg.norm(naive[(L, c)])
                                                  * np.linalg.norm(rows["base"][(L, c)]), 1e-9))})
    res = pd.DataFrame(rec)
    res["shrink_base_to_sft"] = res.cond_base_to_sft / res.naive_norm
    res.to_csv(ROOT / f"results/tables/{a.tag}_conditional_norms.csv", index=False)
    (ROOT / f"results/tables/{a.tag}_conditional_metadata.json").write_text(json.dumps(
        {"n_train": len(prompts), "order": [f"{L}_{c}" for L, c in order],
         "definition": "delta_j^cond = E[write_j^target] - E[write_j^{source + earlier deltas}]"},
        indent=2))

    pd.set_option("display.width", 200)
    print("\n=== conditional vs naive shift magnitude (the correction's own prediction) ===")
    print(res.round(4).to_string(index=False))
    print(f"\nsummed ||delta||:  naive {res.naive_norm.sum():.1f}   "
          f"conditional base->sft {res.cond_base_to_sft.sum():.1f}   "
          f"sft->base {res.cond_sft_to_base.sum():.1f}")
    e = res[res.layer >= 7]
    print(f"downstream half (layers 7-12): naive {e.naive_norm.sum():.1f} vs "
          f"conditional {e.cond_base_to_sft.sum():.1f} "
          f"(shrink to {e.cond_base_to_sft.sum()/e.naive_norm.sum():.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
