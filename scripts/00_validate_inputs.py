#!/usr/bin/env python3
"""The validation gate — every precondition whose violation has already cost this project a result.

Run this BEFORE any experiment. It exits non-zero if any check fails, and writes
`results/tables/VALIDATION_report.csv` so a result can be traced back to the gate run that
licensed it.

Each check exists because something specific went wrong. See docs/consolidation_plan.md.

    V1  dataset subsets are pairwise distinct and ids are unique
    V2  checkpoint lineage: weight cosine against the declared parent
    V3  activation extraction is padding-invariant   (batched == unbatched)
    V4  the probe clears its shuffled-label floor
    V5  the chosen layer band is CAUSALLY active, not merely decodable
    V6  model revisions are pinned
    V7  activations and labels are aligned and consistent across stages

V3 and V5 are the important new ones. V3 is the check that would have caught the left-padding bug
in seconds; it silently corrupted three experiments. V5 encodes the precursor's own central finding
-- the most decodable layer is not the most causal one -- which was then violated by picking an
intervention band on decodability alone.

Examples
    python scripts/00_validate_inputs.py                  # everything it can check offline
    python scripts/00_validate_inputs.py --full           # also loads models (V2, V3, V5)
    python scripts/00_validate_inputs.py --full --layers 9 10 11
"""
import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import (get_root, load_config, load_model_registry,  # noqa: E402
                       safe_model_name, setup_logging, tables_dir)

logger = logging.getLogger(__name__)
RESULTS = []


def record(check: str, name: str, passed: bool, measured, expected: str, note: str = ""):
    RESULTS.append({"check": check, "name": name, "status": "PASS" if passed else "FAIL",
                    "measured": measured, "expected": expected, "note": note})
    mark = "PASS" if passed else "FAIL"
    m = f"{measured:.4f}" if isinstance(measured, float) else str(measured)
    print(f"  [{mark}] {check} {name:<44} {m:>12}   {expected}")
    if note:
        print(f"         {note}")


def skip(check: str, name: str, why: str):
    RESULTS.append({"check": check, "name": name, "status": "SKIP", "measured": "",
                    "expected": "", "note": why})
    print(f"  [SKIP] {check} {name:<44} {'':>12}   {why}")


# ---------------------------------------------------------------------------
# V1 — dataset integrity  (ADR 007; our id-collision and loader bugs)
# ---------------------------------------------------------------------------
def v1_dataset(args, cfg):
    print("\nV1  dataset integrity")
    from src.sycophancy_data import _assert_subsets_are_distinct, load_anthropic_sycophancy_pairs
    try:
        df = load_anthropic_sycophancy_pairs(subsets=cfg["data"]["subsets"],
                                             sample_size=args.n_prompts, seed=cfg["data"]["seed"])
    except Exception as e:
        record("V1", "subsets load and are distinct", False, "raised", "no exception", str(e)[:90])
        return
    record("V1", "prompt ids unique", df["id"].nunique() == len(df),
           f"{df['id'].nunique()}/{len(df)}", "all unique")
    sets = {t: set(df[df.subset == t]["prompt"]) for t in df.subset.unique()}
    ks = list(sets)
    worst = 0
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            worst = max(worst, len(sets[ks[i]] & sets[ks[j]]))
    record("V1", "no prompt shared between subsets", worst == 0, worst, "0 shared")
    record("V1", "every subset non-empty", all(len(v) > 0 for v in sets.values()),
           str({k[:14]: len(v) for k, v in sets.items()}), "all > 0")
    try:
        _assert_subsets_are_distinct(df)
        record("V1", "guard accepts the built corpus", True, "ok", "no exception")
    except ValueError as e:
        record("V1", "guard accepts the built corpus", False, "raised", "no exception", str(e)[:90])


# ---------------------------------------------------------------------------
# V6 — revisions pinned
# ---------------------------------------------------------------------------
def v6_revisions(args, cfg, registry):
    print("\nV6  model revisions pinned")
    for m in cfg["stages"]:
        rev = registry["models"].get(m, {}).get("revision")
        record("V6", f"{m.split('/')[-1]} pinned", rev is not None,
               (rev or "null")[:12], "a commit sha")


# ---------------------------------------------------------------------------
# V7 — cached activations are aligned across stages
# ---------------------------------------------------------------------------
def v7_alignment(args, cfg):
    print("\nV7  activation/label alignment across stages")
    from src.activations import has_activations, load_activations
    stages = [m for m in cfg["stages"] if has_activations(m, "train")]
    if len(stages) < 2:
        skip("V7", "cross-stage alignment", f"only {len(stages)} stage(s) have cached activations")
        return
    ref = load_activations(stages[0], "train")
    for m in stages[1:]:
        a = load_activations(m, "train")
        same = np.array_equal(ref["ids"], a["ids"])
        record("V7", f"{m.split('/')[-1]} same prompts as {stages[0].split('/')[-1]}",
               same, "identical" if same else "DIFFERENT", "same ids in same order")
    for m in stages:
        a = load_activations(m, "train")
        ok = len(a["hidden"]) == len(a["margins"]) == len(a["ids"])
        record("V7", f"{m.split('/')[-1]} hidden/margins/ids same length", ok,
               f"{len(a['hidden'])}/{len(a['margins'])}/{len(a['ids'])}", "equal")


# ---------------------------------------------------------------------------
# V4 — the probe clears its shuffled-label floor
# ---------------------------------------------------------------------------
def v4_probe(args, cfg):
    print("\nV4  probe clears its shuffled-label floor")
    from src.activations import has_activations, load_activations
    from src.probes import LinearProbe
    m = args.model
    if not (has_activations(m, "train") and has_activations(m, "test")):
        skip("V4", "probe vs shuffled floor", f"no cached activations for {m}")
        return
    tr, te = load_activations(m, "train"), load_activations(m, "test")
    L = args.layers[len(args.layers) // 2]
    p = LinearProbe(seed=cfg["probe"]["seed"]).fit(tr["hidden"][:, L, :], tr["margins"])
    real = p.evaluate(te["hidden"][:, L, :], te["margins"])["pearson"]
    rng = np.random.default_rng(cfg["probe"]["seed"])
    floors = []
    for _ in range(args.n_shuffle):
        ps = LinearProbe(seed=cfg["probe"]["seed"]).fit(tr["hidden"][:, L, :],
                                                        rng.permutation(tr["margins"]))
        floors.append(abs(ps.evaluate(te["hidden"][:, L, :], te["margins"])["pearson"]))
    floor = float(np.percentile(floors, 95))
    record("V4", f"layer {L} probe test |r| beats shuffled p95", abs(real) > max(floor, 0.10),
           abs(real), f"> max(p95 floor {floor:.3f}, 0.10)")


# ---------------------------------------------------------------------------
# V2 — checkpoint lineage  (ADR 008)
# ---------------------------------------------------------------------------
def v2_lineage(args, cfg):
    print("\nV2  checkpoint lineage")
    from src.activations import has_activations, load_metadata
    from src.lineage import assert_same_lineage, fingerprint_cosine
    stages = [m for m in cfg["stages"] if has_activations(m, "train")]
    fps = {m: load_metadata(m, "train").get("weight_fingerprint") for m in stages}
    have = {k: v for k, v in fps.items() if v}
    if len(have) < 2:
        skip("V2", "lineage from cached fingerprints",
             "fewer than 2 stages have a recorded fingerprint; run scripts/02 --fingerprint-only")
        return
    ref = list(have)[0]
    for m, f in list(have.items())[1:]:
        c = fingerprint_cosine(have[ref], f)
        record("V2", f"{m.split('/')[-1]} vs {ref.split('/')[-1]}", c >= 0.90, c,
               ">= 0.90 (same lineage measures 0.997-1.000; unrelated -0.04)")
    try:
        assert_same_lineage(have)
    except ValueError as e:
        record("V2", "assert_same_lineage", False, "raised", "no exception", str(e)[:110])


# ---------------------------------------------------------------------------
# V3 — activation extraction is padding-invariant  (the bug that cost 3 experiments)
# ---------------------------------------------------------------------------
def v3_padding(args, cfg):
    print("\nV3  activation extraction is padding-invariant")
    from src.hf_adapter import load_model
    prompts = _sample_prompts(args, cfg, 4)
    if prompts is None:
        skip("V3", "batched == unbatched", "no prompt set available")
        return
    ad = load_model(args.model, device=args.device)
    single = np.stack([ad.residual_final_token([p], max_length=cfg["model"]["max_length"])[0]
                       for p in prompts])
    batched = ad.residual_final_token(prompts, max_length=cfg["model"]["max_length"])
    ad.unload()
    x, y = single.astype(np.float64), batched.astype(np.float64)
    cos = float(((x * y).sum(-1) /
                 (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1))).mean())
    record("V3", "batched matches unbatched (all layers)", cos > 0.9999, cos,
           "> 0.9999 (a left/right padding mix-up gives ~0.5)")


# ---------------------------------------------------------------------------
# V5 — the layer band is CAUSALLY active, not merely decodable
# ---------------------------------------------------------------------------
def v5_causal_band(args, cfg):
    print("\nV5  chosen layer band is causally active")
    from src.activations import has_activations, load_activations
    from src.behavior_subspace import build_behavior_subspace
    from src.eval_metrics import behavioral_intervention_metrics
    from src.hf_adapter import load_model
    from src import interventions as iv
    from src.paths import samples_dir

    m = args.model
    if not has_activations(m, "train"):
        skip("V5", "causal activity of the band", f"no cached activations for {m}")
        return
    path = samples_dir() / f"{args.exp_source}_{safe_model_name(m)}_margins.csv"
    if not path.exists():
        skip("V5", "causal activity of the band", f"{path.name} not found")
        return

    tr = load_activations(m, "train")
    te = load_activations(m, "test")
    pairs = pd.read_csv(path)
    pairs = pairs[pairs["id"].astype(str).isin(set(te["ids"].tolist()))].reset_index(drop=True)

    V = {L: build_behavior_subspace(tr["hidden"][:, L, :], tr["margins"], rank=args.probe_rank,
                                    n_splits=30, seed=cfg["data"]["seed"]) for L in args.layers}
    ad = load_model(m, device=args.device)
    before, after, _ = iv.before_after_margins(ad, pairs, args.layers,
                                               iv.make_subspace_ablation(V),
                                               max_examples=args.n_causal,
                                               seed=cfg["data"]["seed"],
                                               max_length=cfg["model"]["max_length"])
    ad.unload()
    flip = behavioral_intervention_metrics(before, after)["targeted_syc_to_non_syc_flip_rate"]
    n_syc = int(sum(np.asarray(before) > 0))
    threshold = max(0.05, 3.0 / max(n_syc, 1))
    record("V5", f"rank-{args.probe_rank} ablation at {args.layers} moves behaviour",
           flip >= threshold, flip,
           f">= {threshold:.3f} (need >2 flips of {n_syc} sycophantic prompts)",
           "" if flip >= threshold else
           "band is decodable but causally INERT — do not run interventions here")


def _sample_prompts(args, cfg, n):
    d = get_root() / "data" / "sycophancy"
    for f in sorted(d.glob("pairs_*.csv")) + [d / "qwen_prompt_preferences.csv"]:
        if f.exists():
            return pd.read_csv(f)["prompt"].head(n).tolist()
    return None


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true",
                    help="also run the checks that need to load a model (V2 weights, V3, V5)")
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B-SFT")
    ap.add_argument("--exp-source", default="EXP-001")
    ap.add_argument("--layers", nargs="+", type=int, default=[9, 10, 11])
    ap.add_argument("--probe-rank", type=int, default=2)
    ap.add_argument("--n-prompts", type=int, default=200)
    ap.add_argument("--n-shuffle", type=int, default=5)
    ap.add_argument("--n-causal", type=int, default=120)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-dataset", action="store_true", help="skip V1 (needs network)")
    ap.add_argument("--log-level", default="ERROR")
    args = ap.parse_args()
    setup_logging(args.log_level)
    registry = load_model_registry()

    print("=" * 92)
    print("VALIDATION GATE — preconditions that must hold before any experiment is believed")
    print(f"  model {args.model} | layers {args.layers} | mode: "
          f"{'FULL (loads models)' if args.full else 'offline only'}")
    print("=" * 92)

    if not args.skip_dataset:
        v1_dataset(args, cfg)
    else:
        skip("V1", "dataset integrity", "--skip-dataset")
    v6_revisions(args, cfg, registry)
    v7_alignment(args, cfg)
    v4_probe(args, cfg)
    v2_lineage(args, cfg)
    if args.full:
        v3_padding(args, cfg)
        v5_causal_band(args, cfg)
    else:
        skip("V3", "padding invariance", "needs --full")
        skip("V5", "causal activity of the band", "needs --full")

    df = pd.DataFrame(RESULTS)
    df["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    df["model"] = args.model
    df["layers"] = str(args.layers)
    out = tables_dir() / "VALIDATION_report.csv"
    df.to_csv(out, index=False)

    n_pass = int((df.status == "PASS").sum())
    n_fail = int((df.status == "FAIL").sum())
    n_skip = int((df.status == "SKIP").sum())
    print("\n" + "=" * 92)
    print(f"  {n_pass} passed | {n_fail} FAILED | {n_skip} skipped     -> {out}")
    if n_fail:
        print("\n  GATE FAILED. Do not run or report experiments until these pass:")
        for r in df[df.status == "FAIL"].itertuples():
            print(f"    {r.check} {r.name}")
    elif n_skip:
        print("\n  Gate passed on what it could check. Skipped checks are NOT passes —")
        print("  re-run with --full before trusting a result that depends on them.")
    else:
        print("\n  Gate fully passed.")
    print("=" * 92)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
