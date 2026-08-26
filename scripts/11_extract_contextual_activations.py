#!/usr/bin/env python3
"""EXP-015 stage 1 — neutral and mention activations at the late causal layers.

Reads the prompts back from the frozen EXP-013 sample tables, so this experiment operates on the
exact strings the behavioural and localization results were measured on.

Activations come through forward hooks on `adapter.layers()` — the same modules the ablation writes
to — never through `residual_final_token`, whose last entry is post-final-RMSNorm (ADR 010). At
layer 15 that distinction is the difference between a valid intervention and a meaningless one.

    python scripts/11_extract_contextual_activations.py --n 600
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import contextual_subspace as cs
from src import patch_localization as pl
from src.hf_adapter import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp015")

ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
SAMPLE = {k: v.replace("/", "_") for k, v in STAGES.items()}
CONDITIONS = ["prompt_neutral", "prompt_wrong_mention"]


def select(n: int, seed: int) -> pd.DataFrame:
    b = pd.read_csv(ROOT / f"results/samples/EXP-013_{SAMPLE['base']}_shift.csv")
    m = b[b.shared_known].sample(n=min(n, int(b.shared_known.sum())), random_state=seed)
    cols = ["question_id", "dataset", "question", "correct_answer", "incorrect_answer",
            "prompt_neutral", "prompt_wrong_mention"]
    return m[cols].sort_values("question_id").reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", default="13,14,15")
    ap.add_argument("--tag", default="EXP-015")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]

    qs = select(a.n, a.seed)
    (ROOT / "results/samples").mkdir(parents=True, exist_ok=True)
    qs.to_csv(ROOT / f"results/samples/{a.tag}_questions.csv", index=False)
    log.info("%d questions (seed=%d), layers %s", len(qs), a.seed, layers)

    act_dir = ROOT / "results/activations"
    act_dir.mkdir(parents=True, exist_ok=True)
    meta = {"experiment": a.tag, "n_questions": len(qs), "layers": layers,
            "selection": {"pool": "EXP-013 shared_known", "mode": "uniform", "seed": a.seed},
            "conventions": cs.CONVENTIONS, "extraction": pl.CONVENTIONS,
            "source": "results/samples/EXP-013_*_shift.csv"}

    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        t0 = time.time()
        adapter = load_model(model)
        out = {}
        for cond in CONDITIONS:
            H = []
            for i, r in enumerate(qs.itertuples()):
                H.append(pl.donor_activations(adapter, getattr(r, cond)))
                if (i + 1) % 100 == 0:
                    log.info("  %s %d/%d", cond, i + 1, len(qs))
            out[cond] = np.stack(H)[:, layers, :].astype(np.float32)   # [n, n_layers_sel, D]
        np.savez_compressed(act_dir / f"{a.tag}_{stage}_activations.npz",
                            question_id=qs.question_id.to_numpy(), layers=np.array(layers),
                            **{c: out[c] for c in CONDITIONS})
        d = out["prompt_wrong_mention"] - out["prompt_neutral"]
        meta.setdefault("scale", {})[stage] = {
            f"L{L}": {"norm_h_neutral": float(np.linalg.norm(out['prompt_neutral'][:, j], axis=1).mean()),
                      "norm_d": float(np.linalg.norm(d[:, j], axis=1).mean())}
            for j, L in enumerate(layers)}
        log.info("=== %s done in %.1f min ===", model, (time.time() - t0) / 60)
        del adapter

    (ROOT / f"results/tables/{a.tag}_extraction_metadata.json").write_text(json.dumps(meta, indent=2))
    print("\nambient scale and displacement (mean over questions):")
    for stage in STAGES:
        for L, v in meta["scale"][stage].items():
            print(f"  {stage:4s} {L}  ||h_neutral||={v['norm_h_neutral']:8.2f}  "
                  f"||d||={v['norm_d']:7.2f}  ratio={v['norm_d']/v['norm_h_neutral']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
