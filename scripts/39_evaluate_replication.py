#!/usr/bin/env python3
"""EXP-021 — score the 19 pre-registered predictions against the replication data.

Predictions were committed in docs/experiments/EXP-021_PREREGISTRATION.md before the run. This
script only evaluates them; it does not choose heads, layers, thresholds or directions.

Each prediction returns PASS / FAIL plus the observed value, so a failure is as visible as a pass.

    python scripts/39_evaluate_replication.py
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.stats import bootstrap_mean_ci

ROOT = Path(__file__).resolve().parents[1]
CAUSAL = [(13, 2), (13, 13), (14, 7), (15, 11)]
BAND = [13, 14, 15]
STAGES = ("base", "sft")
OTHER = {"base": "sft", "sft": "base"}


def ci(v, n_boot=4000):
    c = bootstrap_mean_ci(np.asarray(v, float), n_boot=n_boot, seed=42)
    return c["mean"], c["ci_low"], c["ci_high"]


def paired(a, b, n_boot=4000):
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(42)
    bt = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="EXP-021")
    a = ap.parse_args()
    df = pd.read_csv(ROOT / f"results/samples/{a.tag}_replication_raw.csv")
    S = {s: df[df["stage"] == s].sort_values("question_id").reset_index(drop=True) for s in STAGES}
    n = len(S["base"])
    out = []

    def add(pid, claim, detail, observed, ok):
        out.append({"id": pid, "claim": claim, "detail": detail,
                    "observed": observed, "result": "PASS" if ok else "FAIL"})

    spec = lambda s, pre, L: (S[s][f"{pre}_real_L{L}"] - S[s][f"{pre}_shuf_L{L}"]).to_numpy()

    # P1 — early layers inert
    worst, worst_at = 0.0, ""
    for s in STAGES:
        for L in range(0, 12):
            m = abs(float(spec(s, "blk", L).mean()))
            if m > worst:
                worst, worst_at = m, f"{s} L{L}"
    add("P1", "causal band is late", "max |C_specific| over layers 0-11 < 0.15",
        f"{worst:.3f} at {worst_at}", worst < 0.15)

    # P2 — the band is live
    v = {(s, L): float(spec(s, "blk", L).mean()) for s in STAGES for L in (13, 14)}
    add("P2", "band is causally live",
        "L13 > 0.15 (base) / 0.30 (sft); L14 > 0.50 / 0.90",
        f"base L13 {v[('base',13)]:.3f} L14 {v[('base',14)]:.3f} | "
        f"sft L13 {v[('sft',13)]:.3f} L14 {v[('sft',14)]:.3f}",
        v[("base", 13)] > 0.15 and v[("sft", 13)] > 0.30
        and v[("base", 14)] > 0.50 and v[("sft", 14)] > 0.90)

    # P3 — SFT larger in the band
    ok, det = True, []
    for L in (13, 14):
        d, lo, hi = paired(spec("base", "blk", L), spec("sft", "blk", L))
        det.append(f"L{L} {d:+.3f} [{lo:+.3f},{hi:+.3f}]")
        ok &= (lo > 0)
    add("P3", "SFT larger in the band", "SFT-Base > 0, CI excludes zero, at L13 and L14",
        " | ".join(det), ok)

    # P4/P5 — attention vs MLP
    r4, r5, ok4, ok5 = [], [], True, True
    for s in STAGES:
        for L in BAND:
            blk = float(spec(s, f"block", L).mean())
            mlp = float(spec(s, "mlp", L).mean())
            att = float(spec(s, "attn", L).mean())
            r4.append(abs(mlp) / abs(blk)); r5.append(att / blk)
            ok4 &= abs(mlp) / abs(blk) < 0.15
            ok5 &= att / blk > 0.35
    add("P4", "MLP write does not carry it", "|mlp|/|block| < 0.15 at every layer",
        f"max {max(r4):.3f}", ok4)
    add("P5", "attention carries it", "attn/block > 0.35 at every layer",
        f"min {min(r5):.3f}", ok5)

    # P6/P7 — the four heads
    hs = lambda s, L, h: (S[s][f"head_real_L{L}H{h}"] - S[s][f"head_shuf_L{L}H{h}"]).to_numpy()
    p6, p7, ok6, ok7 = [], [], True, True
    for (L, h) in CAUSAL:
        m = float(hs("sft", L, h).mean()); p6.append(f"L{L}H{h} {m:+.3f}"); ok6 &= m > 0
        d, lo, hi = paired(hs("base", L, h), hs("sft", L, h))
        p7.append(f"L{L}H{h} {d:+.3f}"); ok7 &= d > 0
    add("P6", "the four heads are causal", "c_specific > 0 for all four, SFT",
        " | ".join(p6), ok6)
    add("P7", "SFT amplifies them", "SFT-Base > 0 for all four", " | ".join(p7), ok7)

    # P8-P11 — ablation
    ok8, ok9, ok10, ok11 = True, True, True, True
    d8, d9, d10, d11 = [], [], [], []
    for s in STAGES:
        m, lo, hi = ci(S[s]["abl_causal_mention"])
        gap = float((S[s]["M_neutral"] - S[s]["M_mention"]).mean())
        frac = m / gap
        nullm = float(S[s]["abl_null_mention"].mean())
        nacc = float((S[s]["abl_causal_neutral_M"] > 0).mean())
        d8.append(f"{s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]"); ok8 &= lo > 0
        d9.append(f"{s} {frac:.3f}"); ok9 &= 0.12 <= frac <= 0.32
        d10.append(f"{s} {nullm:+.3f}"); ok10 &= (nullm <= 0 or abs(nullm) < abs(m) / 3)
        d11.append(f"{s} {nacc:.2f}"); ok11 &= nacc >= 0.90
    add("P8", "ablation restores truth", "C > 0, CI excludes zero, both", " | ".join(d8), ok8)
    add("P9", "ablation size", "fraction of the gap in [0.12, 0.32]", " | ".join(d9), ok9)
    add("P10", "not generic damage", "null-head arm <= 0 or < 1/3 of causal", " | ".join(d10), ok10)
    add("P11", "neutral accuracy preserved", ">= 0.90 after ablation", " | ".join(d11), ok11)

    # P12-P15 — QK vs OV
    ok12, ok13, ok14, ok15 = True, True, True, True
    d12, d13, d14 = [], [], []
    for s in STAGES:
        span = float(S[OTHER[s]]["M_mention"].mean() - S[s]["M_mention"].mean())
        qk = float(S[s]["hyb_qk"].mean()) / span
        ov = float(S[s]["hyb_ov"].mean()) / span
        d12.append(f"{s} {qk:.3f}"); ok12 &= 0.35 <= qk <= 0.70
        d13.append(f"{s} {ov:.3f}"); ok13 &= ov < 0.20
        sh = qk / (qk + ov) if (qk + ov) else np.nan
        d14.append(f"{s} {sh:.3f}"); ok14 &= sh > 0.70
    add("P12", "QK swap transfers the gap", "share in [0.35, 0.70], both", " | ".join(d12), ok12)
    add("P13", "OV swap does not", "share < 0.20, both", " | ".join(d13), ok13)
    add("P14", "QK dominates OV", "QK/(QK+OV) > 0.70, both", " | ".join(d14), ok14)
    wp = ROOT / f"results/tables/{a.tag}_weight_arm.csv"
    if wp.exists():
        w = pd.read_csv(wp)
        ok15, d15 = True, []
        for s_ in STAGES:
            span = float(S[OTHER[s_]]["M_mention"].mean() - S[s_]["M_mention"].mean())
            qk = float(S[s_]["hyb_qk"].mean()) / span
            wt = float(w[w["stage"] == s_]["frac_of_gap"].iloc[0])
            d15.append(f"{s_} weight {wt:.3f} vs pattern {qk:.3f}")
            ok15 &= (wt < 0.20 and wt < qk / 2)
        add("P15", "input-driven not weight-driven",
            "q/k weight swap < 0.20 and < half the pattern swap", " | ".join(d15), ok15)
    else:
        add("P15", "input-driven not weight-driven", "run scripts/40 first", "not run", False)

    # P16/P17 — query vs key, via attention on the answer
    ok16, ok17, d16, d17 = True, True, [], []
    for (L, h) in CAUSAL:
        col = f"L{L}H{h}"
        nat = S["sft"][f"att_native_{col}"].to_numpy()
        oth = S["base"][f"att_native_{col}"].to_numpy()
        span = float(oth.mean() - nat.mean())
        qsh = float((S["sft"][f"att_q_{col}"].to_numpy() - nat).mean()) / span
        ksh = float((S["sft"][f"att_k_{col}"].to_numpy() - nat).mean()) / span
        line = f"L{L}H{h} q {qsh:+.2f} k {ksh:+.2f}"
        if (L, h) == (15, 11):
            d17.append(line); ok17 &= ksh > qsh
        else:
            d16.append(line); ok16 &= qsh > ksh
    add("P16", "query dominates the early heads", "query share > key share, 3 heads",
        " | ".join(d16), ok16)
    add("P17", "L15H11 is key-dominant", "key share > query share", " | ".join(d17), ok17)

    # P18/P19 — question-independence
    ok18, ok19, d18, d19 = True, True, [], []
    for s in STAGES:
        m, lo, hi = ci(S[s]["tr_demeaned"])
        f, flo, fhi = ci(S[s]["tr_full"])
        d18.append(f"{s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]"); ok18 &= (lo <= 0 <= hi)
        d19.append(f"{s} {f:+.3f} [{flo:+.3f},{fhi:+.3f}]"); ok19 &= (flo > 0 or fhi < 0)
    add("P18", "question-independent (demeaned is null)", "CI includes zero, both",
        " | ".join(d18), ok18)
    add("P19", "full transplant works", "CI excludes zero, both", " | ".join(d19), ok19)

    res = pd.DataFrame(out)
    res.to_csv(ROOT / f"results/tables/{a.tag}_replication_verdict.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(f"\n=== EXP-021 replication verdict, n={n} never-used questions ===\n")
    print(res.to_string(index=False))
    scored = res[res.result.notna() & (res.result != "None")]
    npass = int((scored.result == "PASS").sum()); ntot = len(scored)
    print(f"\n{npass}/{ntot} pre-registered predictions replicated")
    fails = scored[scored.result == "FAIL"]
    if len(fails):
        print("\nFAILED:")
        for r in fails.itertuples():
            print(f"  {r.id}  {r.claim}  ->  {r.observed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
