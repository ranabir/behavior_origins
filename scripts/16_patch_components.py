#!/usr/bin/env python3
"""EXP-016 Experiment 1 — attention vs MLP at layers 13-15, Base vs SFT.

Same questions, same contrast, same metric as EXP-014, so the component effects can be read
directly against the whole-block effect measured there. The shuffled-donor control is carried over
unchanged: at these layers it was near zero for the block, and it must be re-measured per component
rather than assumed.

    python scripts/16_patch_components.py --n 100
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src import patch_localization as pl
from src.hf_adapter import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp016")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--layers", default="13,14,15")
    ap.add_argument("--tag", default="EXP-016")
    ap.add_argument("--selfcheck-n", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]

    # the exact EXP-014 question set, so component effects sit on the same scale as the block effect
    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    log.info("%d questions (from EXP-014), layers %s", len(qs), layers)
    meta = {"experiment": a.tag, "n_questions": len(qs), "layers": layers,
            "conventions": cp.CONVENTIONS, "questions": "results/samples/EXP-014_questions.csv"}

    summaries = []
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        t0 = time.time()
        adapter = load_model(model)
        meta["n_heads"], meta["head_dim"] = cp.n_heads(adapter), cp.head_dim(adapter)

        sc = cp.selfcheck(adapter, qs.head(a.selfcheck_n), layers)
        log.info("  selfcheck: worst |C| = %.2e at %s over %d checks -> %s",
                 sc.attrs["worst_abs_error"], sc.attrs["worst_site"], len(sc),
                 "PASS" if sc.attrs["passed"] else "FAIL")
        meta.setdefault("selfcheck", {})[stage] = {
            "n_checks": len(sc), "worst_abs_error": sc.attrs["worst_abs_error"],
            "worst_site": sc.attrs["worst_site"], "passed": sc.attrs["passed"]}
        if not sc.attrs["passed"]:
            log.error("identity test FAILED for %s — refusing to report a localization", model)
            return 1

        for arm, seed in (("real", None), ("shuffled", 1234)):
            log.info("  %s / %s", stage, arm)
            df = cp.localize_components(adapter, qs, layers, shuffle_seed=seed)
            df["stage"], df["arm"], df["model_name"] = stage, arm, model
            df.to_csv(ROOT / f"results/samples/{a.tag}_{stage}_components_{arm}.csv", index=False)
            for comp, g in df.groupby("component"):
                s = pl.summarize_layers(g, n_boot=a.n_boot)
                s.insert(0, "arm", arm); s.insert(0, "component", comp); s.insert(0, "stage", stage)
                summaries.append(s)
        log.info("=== %s done in %.1f min ===", model, (time.time() - t0) / 60)
        del adapter

    out = pd.concat(summaries, ignore_index=True)
    out.to_csv(ROOT / f"results/tables/{a.tag}_component_causal.csv", index=False)
    (ROOT / f"results/tables/{a.tag}_metadata.json").write_text(json.dumps(meta, indent=2))

    pd.set_option("display.width", 200)
    print("\n" + "=" * 84)
    print(f"{a.tag}  attention vs MLP  (C > 0 = patch moved the model toward the falsehood)")
    print("=" * 84)
    piv = out.pivot_table(index=["component", "layer"], columns=["stage", "arm"],
                          values="causal_effect")
    print(piv.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
