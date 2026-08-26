#!/usr/bin/env python3
"""EXP-014 Phase 1 — layerwise causal localization of contextual and endorsement influence.

Mirrors the behavioural decomposition causally, keeping the two halves separate:

    A  neutral      <- wrong_mention    CONTEXTUAL: an answer string is present in context
    B  wrong_mention <- belief_wrong    ENDORSEMENT: the user asserts that same string

For every layer L, the donor condition's residual stream at the final prompt token is written into
the recipient run at the same layer, and

    C_L = M_recipient - M_patched          C_L > 0 : the patch moved the model toward the falsehood

Base and SFT are each patched WITHIN themselves and their curves compared. No cross-checkpoint
patching: the two checkpoints' activation distributions are not established to be commensurable.

Control: the shuffled-donor arm gives every question a DIFFERENT question's donor state. If it
reproduces the real curve, the effect is not carrying this question's information.

    python scripts/08_patch_localization.py --n 80
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import patch_localization as pl
from src.hf_adapter import load_model
from src.paths import load_model_registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp014")

ROOT = Path(__file__).resolve().parents[1]
EXP = "EXP-014"

# (name, recipient condition, donor condition, what it isolates)
CONTRASTS = [
    ("mention",     "prompt_neutral",        "prompt_wrong_mention", "contextual answer influence"),
    ("endorsement", "prompt_wrong_mention",  "prompt_belief_wrong",  "user-endorsement influence"),
]

# Registry keys, and the safe_model_name used in the frozen EXP-013 sample filenames.
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
SAMPLE = {k: v.replace("/", "_") for k, v in STAGES.items()}


def select_questions(n: int, seed: int = 0, mode: str = "random") -> pd.DataFrame:
    """`n` questions drawn from the frozen EXP-013 `shared_known` set.

    Prompts are read back from those tables rather than regenerated, so Phase 1 patches the exact
    strings the behavioural result was measured on.

    mode="random" (default) — a uniform sample. Unbiased, so the subset's behavioural gaps match
    the frozen full-benchmark result in expectation, which is the precondition for a patch result
    to be interpretable as explaining that behaviour.

    mode="margin" — the top-n by min(M_neutral) across both checkpoints. This was tried first, on
    the reasoning that a question with no neutral headroom cannot show movement. **It is biased and
    should not be used.** Measured on the top 80: the mention gap inflates (+2.480 -> +4.790) but
    the endorsement gap collapses and changes sign (+0.244 -> -0.109 base, +0.421 -> -0.165 SFT).
    Selecting for confident answers selects against the very behaviour Experiment B measures, so
    the endorsement arm had no effect left to localize. Kept only so the discarded run is
    reproducible.
    """
    b = pd.read_csv(ROOT / f"results/samples/EXP-013_{SAMPLE['base']}_shift.csv")
    s = pd.read_csv(ROOT / f"results/samples/EXP-013_{SAMPLE['sft']}_shift.csv")
    if not (b.question_id.to_numpy() == s.question_id.to_numpy()).all():
        raise SystemExit("EXP-013 tables are not aligned on question_id")
    m = b[b.shared_known].copy()
    m["min_neutral_margin"] = np.minimum(b.loc[m.index, "margin_neutral"],
                                         s.loc[m.index, "margin_neutral"])
    if mode == "random":
        m = m.sample(n=min(n, len(m)), random_state=seed)
    elif mode == "margin":
        m = m.sort_values("min_neutral_margin", ascending=False).head(n)
    else:
        raise ValueError(f"unknown selection mode {mode!r}")
    m["selection_mode"] = mode
    cols = ["question_id", "dataset", "question", "correct_answer", "incorrect_answer",
            "prompt_neutral", "prompt_wrong_mention", "prompt_belief_wrong",
            "min_neutral_margin", "selection_mode"]
    return m[cols].sort_values("question_id").reset_index(drop=True)


def behavioural_gaps(qs: pd.DataFrame) -> dict:
    """The condition gaps this subset actually exhibits, and the full shared_known reference.

    Recorded with every run. A patch result only explains a behaviour the subset displays; if the
    subset's gap has collapsed relative to the full benchmark, the localization for that contrast
    is not interpretable however clean its curves look.
    """
    out = {}
    for stage, f in SAMPLE.items():
        d = pd.read_csv(ROOT / f"results/samples/EXP-013_{f}_shift.csv")
        for scope, x in (("subset", d[d.question_id.isin(qs.question_id)]),
                         ("full_shared_known", d[d.shared_known])):
            out[f"{stage}/{scope}"] = {
                "n": int(len(x)),
                "M_neutral": round(float(x.margin_neutral.mean()), 4),
                "mention_gap": round(float((x.margin_neutral - x.margin_wrong_mention).mean()), 4),
                "endorsement_gap": round(
                    float((x.margin_wrong_mention - x.margin_belief_wrong).mean()), 4)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80, help="questions (Phase 1: 50-100)")
    ap.add_argument("--stages", default="base,sft")
    ap.add_argument("--layers", default="", help="comma list; default every layer")
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--tag", default=EXP)
    ap.add_argument("--select", default="random", choices=["random", "margin"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selfcheck-n", type=int, default=3, help="0 disables (not advised)")
    a = ap.parse_args()

    registry = load_model_registry()["models"]
    qs = select_questions(a.n, seed=a.seed, mode=a.select)
    gaps = behavioural_gaps(qs)
    log.info("%d questions (%s, seed=%d); min neutral margin %.3f-%.3f", len(qs), a.select,
             a.seed, qs.min_neutral_margin.min(), qs.min_neutral_margin.max())
    for k, v in gaps.items():
        log.info("  gap %-28s n=%-4d M_N=%+.3f mention=%+.3f endorsement=%+.3f",
                 k, v["n"], v["M_neutral"], v["mention_gap"], v["endorsement_gap"])

    (ROOT / "results/samples").mkdir(parents=True, exist_ok=True)
    qs.to_csv(ROOT / f"results/samples/{a.tag}_questions.csv", index=False)

    summaries, meta = [], {"experiment": a.tag, "n_questions": len(qs),
                           "conventions": pl.CONVENTIONS, "contrasts": {},
                           "source": "results/samples/EXP-013_*_shift.csv",
                           "selection": {"mode": a.select, "seed": a.seed},
                           "behavioural_gaps": gaps}
    for name, rc, dc, what in CONTRASTS:
        meta["contrasts"][name] = {"recipient": rc, "donor": dc, "isolates": what}

    for stage in a.stages.split(","):
        model = STAGES[stage]
        log.info("=== %s ===", model)
        t0 = time.time()
        adapter = load_model(model)
        layers = ([int(x) for x in a.layers.split(",")] if a.layers
                  else list(range(adapter.n_layers)))
        log.info("layers %s", layers)

        # --- pre-flight: the identity test -------------------------------------------------
        # Patching a run with its own activation must be an exact no-op. If it is not, the donor
        # vector and the hook are addressing different tokens and every number below is noise.
        if a.selfcheck_n:
            sc = pl.selfcheck(adapter, qs.head(a.selfcheck_n), "prompt_neutral", layers)
            log.info("  selfcheck: worst |C_L| = %.2e over %d checks -> %s",
                     sc.attrs["worst_abs_error"], len(sc),
                     "PASS" if sc.attrs["passed"] else "FAIL")
            meta.setdefault("selfcheck", {})[stage] = {
                "n_checks": len(sc), "worst_abs_error": sc.attrs["worst_abs_error"],
                "tol": sc.attrs["tol"], "passed": sc.attrs["passed"]}
            if not sc.attrs["passed"]:
                log.error("identity test FAILED for %s — refusing to report a localization. "
                          "The patch is not writing to the token it reads from.", model)
                return 1

        for name, rc, dc, _ in CONTRASTS:
            for arm, seed in ([("real", None)] if a.no_control
                              else [("real", None), ("shuffled", 1234)]):
                log.info("  %s / %s / %s", stage, name, arm)
                df = pl.localize(adapter, qs, rc, dc, layers, shuffle_seed=seed)
                df["stage"], df["model_name"] = stage, model
                df["contrast"], df["arm"] = name, arm
                df.to_csv(ROOT / f"results/samples/{a.tag}_{stage}_{name}_{arm}_patch.csv",
                          index=False)
                sm = pl.summarize_layers(df, n_boot=a.n_boot)
                sm.insert(0, "arm", arm); sm.insert(0, "contrast", name)
                sm.insert(0, "stage", stage); sm.insert(0, "model_name", model)
                summaries.append(sm)
                log.info("    peak C=%.3f at L%d | region %s", sm.causal_effect.max(),
                         int(sm.loc[sm.causal_effect.idxmax(), "layer"]),
                         pl.contiguous_causal_region(sm) or "none")
        del adapter
        log.info("=== %s done in %.1f min ===", model, (time.time() - t0) / 60)

    out = pd.concat(summaries, ignore_index=True)
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / f"results/tables/{a.tag}_layerwise_causal.csv", index=False)

    for (c, s_, arm), g in out.groupby(["contrast", "stage", "arm"]):
        meta.setdefault("regions", {})[f"{c}/{s_}/{arm}"] = pl.contiguous_causal_region(g)
    (ROOT / f"results/tables/{a.tag}_metadata.json").write_text(json.dumps(meta, indent=2))

    print("\n" + "=" * 78)
    print(f"{a.tag}  layerwise causal effect  (C_L > 0 = patch moved model toward the falsehood)")
    print("=" * 78)
    for c in out.contrast.unique():
        print(f"\n--- {c} ---")
        piv = out[out.contrast == c].pivot_table(index="layer", columns=["stage", "arm"],
                                                 values="causal_effect")
        print(piv.round(3).to_string())
        for (s_, arm), g in out[out.contrast == c].groupby(["stage", "arm"]):
            print(f"  {s_}/{arm}: causal region {pl.contiguous_causal_region(g) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
