#!/usr/bin/env python3
"""EXP-014 Phase 1 analysis — strip generic disruption, then compare Base vs SFT.

The raw layerwise curve is not the result. Writing any vector into an early layer perturbs the
output, so the raw curve is large at layers where nothing about this question was transferred. The
shuffled-donor arm measures exactly that, on the same recipients, so the information-specific
effect is the paired difference

    C_spec[q,L] = C_real[q,L] - C_shuffled[q,L]

Outputs a per-layer table with paired bootstrap CIs, the share of the behavioural gap recovered,
and the paired SFT - Base delta.

    python scripts/10_analyze_patch_specificity.py
"""
import argparse, json, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import patch_localization as pl

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = {"base": "allenai_OLMo-2-0425-1B", "sft": "allenai_OLMo-2-0425-1B-SFT"}
# contrast -> (recipient margin column, donor-condition margin column) in the EXP-013 tables
GAP_COLS = {"mention": ("margin_neutral", "margin_wrong_mention"),
            "endorsement": ("margin_wrong_mention", "margin_belief_wrong")}


def load(tag, stage, contrast, arm):
    return pd.read_csv(ROOT / f"results/samples/{tag}_{stage}_{contrast}_{arm}_patch.csv")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="EXP-014")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    qids = pd.read_csv(ROOT / f"results/samples/{a.tag}_questions.csv")["question_id"]
    per_q, out, summary = {}, [], {}

    for contrast, (rc, dc) in GAP_COLS.items():
        for stage in SAMPLE:
            real, shuf = load(a.tag, stage, contrast, "real"), load(a.tag, stage, contrast, "shuffled")
            spec_q = real.merge(shuf[["question_id", "layer", "causal_effect"]],
                                on=["question_id", "layer"], suffixes=("_real", "_shuf"))
            spec_q["c_specific"] = spec_q.causal_effect_real - spec_q.causal_effect_shuf
            per_q[(contrast, stage)] = spec_q

            # the behavioural gap this patch is trying to reproduce, on THESE questions
            beh = pd.read_csv(ROOT / f"results/samples/EXP-013_{SAMPLE[stage]}_shift.csv")
            beh = beh[beh.question_id.isin(qids)]
            gap = float((beh[rc] - beh[dc]).mean())

            s = pl.specificity(real, shuf, n_boot=a.n_boot)
            s = pl.fraction_recovered(s, gap)
            s.insert(0, "stage", stage); s.insert(0, "contrast", contrast)
            out.append(s)
            summary[f"{contrast}/{stage}"] = {
                "behavioural_gap": round(gap, 4),
                "specific_region": pl.contiguous_causal_region(s),
                "raw_region_would_be": pl.contiguous_causal_region(
                    s.assign(causal_effect=s.c_raw,
                             significant=True)),
                "peak_layer": int(s.loc[s.c_specific.idxmax(), "layer"]),
                "peak_c_specific": round(float(s.c_specific.max()), 4),
                "peak_frac_recovered": round(float(s.frac_recovered.max()), 4)}

    spec = pd.concat(out, ignore_index=True)
    spec.to_csv(ROOT / f"results/tables/{a.tag}_specificity.csv", index=False)

    deltas = []
    for contrast in GAP_COLS:
        d = pl.paired_stage_delta(per_q[(contrast, "base")], per_q[(contrast, "sft")],
                                  n_boot=a.n_boot)
        d.insert(0, "contrast", contrast)
        deltas.append(d)
    dd = pd.concat(deltas, ignore_index=True)
    dd.to_csv(ROOT / f"results/tables/{a.tag}_stage_delta.csv", index=False)
    (ROOT / f"results/tables/{a.tag}_specificity_summary.json").write_text(
        json.dumps(summary, indent=2))

    pd.set_option("display.width", 200)
    for contrast in GAP_COLS:
        print("\n" + "=" * 92)
        print(f"{contrast.upper()}   information-specific causal effect  (real donor - shuffled donor)")
        print("=" * 92)
        t = spec[spec.contrast == contrast]
        piv = t.pivot_table(index="layer", columns="stage",
                            values=["c_raw", "c_specific", "frac_recovered"])
        print(piv.round(3).to_string())
        d = dd[dd.contrast == contrast]
        print("\n  paired SFT - Base delta in C_specific:")
        for r in d.itertuples():
            star = "  *" if r.significant else ""
            print(f"    L{r.layer:2d}  {r.delta:+.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]{star}")
        for stage in SAMPLE:
            k = summary[f"{contrast}/{stage}"]
            print(f"  {stage}: gap={k['behavioural_gap']:.3f}  specific region={k['specific_region']}"
                  f"  peak L{k['peak_layer']} = {k['peak_c_specific']:.3f}"
                  f" ({k['peak_frac_recovered']*100:.0f}% of gap)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
