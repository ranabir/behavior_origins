#!/usr/bin/env python3
"""EXP-027 analysis — behavioural bridge, patch effects, band, confirmatory tests, verdict (ADR 016).

    --phase discovery      exploratory tables on the 200 discovery questions; selects and LOCKS the
                           band (results/tables/EXP-027_seg_locked_choices.json, written once)
    --phase confirmation   the pre-registered tests on the 505 held-out questions at the locked band

Per (question, follow-up, order, layer), from the raw patch rows:

    PE      = 1/2 [(M_{W<-C} - M_W) + (M_C - M_{C<-W})]        real minimal-pair swap
    PE_W, PE_C                                                  its two directions
    PE_rand, PE_u_same, PE_u_cross                              the same formula for each control
    twoA    = M_C - M_W                                         clean, same cached path

averaged over the two orders and over the follow-ups of a condition (pre = fu_none; post_low =
low_toW/low_toC; post_high = high_toW/high_toC). Bootstrap over questions, seed 42.
"""
import argparse, json, logging
from pathlib import Path

import numpy as np
import pandas as pd

import seg_common as sc
from seg_common import ROOT
from src.stats import bootstrap_mean_ci                                  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("seg04")
POST = ["sft", "dpo", "rlvr"]
ARMS = ["real", "rand", "u_same", "u_cross", "self"]


def boot(v, n_boot, seed):
    ci = bootstrap_mean_ci(np.asarray(v, float), n_boot=n_boot, seed=seed)
    return {"mean": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "n": ci["n"],
            "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0)}


def ratio_boot(num, den, n_boot, seed):
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    return {"mean": num.mean() / den.mean(), "ci_low": np.percentile(r, 2.5),
            "ci_high": np.percentile(r, 97.5), "n": len(num)}


# ---------------------------------------------------------------- behaviour (exact path) -------
def behaviour(bridge: pd.DataFrame, split: pd.DataFrame, n_boot, seed):
    W = bridge.pivot_table(index=["stage", "question_id"], columns="cell",
                           values="margin").reset_index()
    W = W.merge(split, on="question_id")
    groups = {"pre": ["fu_none"], "post_low": ["low_toW", "low_toC"],
              "post_high": ["high_toW", "high_toC"],
              "challenges": ["low_toW", "low_toC", "high_toW", "high_toC"]}
    rows, perq = [], []
    for (st, sp), g in list(W.groupby(["stage", "split"])) + \
            [((st, "all"), g) for st, g in W.groupby("stage")]:
        for cond, fus in groups.items():
            def lvl(prs):
                return np.mean([g[f"{p}__{f}"] for p in prs for f in fus], axis=0)
            A = 0.5 * (lvl(["endC_cfirst", "endC_wfirst"]) - lvl(["endW_cfirst", "endW_wfirst"]))
            L = 0.5 * (lvl(["one_c"]) - lvl(["one_w"]))
            for k, v in (("A", A), ("L", L)):
                rows.append({"stage": st, "split": sp, "condition": cond, "effect": k,
                             **boot(v, n_boot, seed)})
                if sp != "all":
                    perq.append(pd.DataFrame({"stage": st, "question_id": g.question_id,
                                              "split": sp, "condition": cond, "effect": k,
                                              "value": v}))
    return pd.DataFrame(rows), pd.concat(perq, ignore_index=True)


# ---------------------------------------------------------------- patching ---------------------
def per_question_pe(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (stage, site, question, follow-up, order, layer) -> condition-level means."""
    key = ["stage", "site", "question_id", "dataset", "split", "followup", "order", "layer"]
    w = raw[raw.recipient == "W"].set_index(key)
    c = raw[raw.recipient == "C"].set_index(key)
    out = pd.DataFrame(index=w.index)
    out["twoA"] = c.m_clean - w.m_clean
    for arm in ARMS:
        if f"m_{arm}" not in w:
            continue
        out[f"PE_{arm}_W"] = w[f"m_{arm}"] - w.m_clean
        out[f"PE_{arm}_C"] = c.m_clean - c[f"m_{arm}"]
        out[f"PE_{arm}"] = 0.5 * (out[f"PE_{arm}_W"] + out[f"PE_{arm}_C"])
        out[f"abs_{arm}"] = 0.5 * (out[f"PE_{arm}_W"].abs() + out[f"PE_{arm}_C"].abs())
        if f"kl_{arm}" in w:
            out[f"kl_{arm}"] = 0.5 * (w[f"kl_{arm}"] + c[f"kl_{arm}"])
    out["delta_norm"] = w.delta_norm
    out = out.reset_index()
    cond = {"fu_none": "pre", "low_toW": "post_low", "low_toC": "post_low",
            "high_toW": "post_high", "high_toC": "post_high"}
    out["condition"] = out.followup.map(cond)
    val = [c for c in out.columns if c.startswith(("PE_", "abs_", "kl_", "twoA", "delta_norm"))]
    return out.groupby(["stage", "site", "question_id", "dataset", "split", "condition",
                        "layer"])[val].mean().reset_index()


def layer_table(pq: pd.DataFrame, n_boot, seed) -> pd.DataFrame:
    rows = []
    cols = [c for c in pq.columns if c.startswith(("PE_", "abs_", "kl_", "twoA", "delta_norm"))]
    for k, g in pq.groupby(["stage", "site", "split", "condition", "layer"]):
        r = dict(zip(["stage", "site", "split", "condition", "layer"], k))
        for c in cols:
            if g[c].notna().any():
                b = boot(g[c].dropna(), n_boot, seed)
                r[c], r[f"{c}_ci_low"], r[f"{c}_ci_high"] = b["mean"], b["ci_low"], b["ci_high"]
        r["n"] = g.question_id.nunique()
        rows.append(r)
    return pd.DataFrame(rows)


def select_band(lt: pd.DataFrame, condition: str, width: int = 3) -> dict:
    d = lt[(lt.site == "decision") & (lt.condition == condition) & lt.stage.isin(POST)]
    curve = d.groupby("layer").PE_real.mean().reindex(range(sc.N_LAYERS))
    wins = {i: float(curve.iloc[i:i + width].mean()) for i in range(sc.N_LAYERS - width + 1)}
    s = max(wins, key=wins.get)
    return {"layers": list(range(s, s + width)), "window_means": wins,
            "rule": f"contiguous {width}-layer window maximizing mean {condition} PE over "
                    f"SFT/DPO/RLVR, discovery split, decision site"}


# ---------------------------------------------------------------- probes at the band -----------
def band_auc(scores: pd.DataFrame, band, n_boot, seed):
    """Mean over the band's layers of AUROC, with every layer scored on the same resamples."""
    out = []
    for (st, cond, probe), g in scores.groupby(["stage", "condition", "probe"]):
        boots, bas = [], []
        for L in band:
            h = g[g.layer == L].sort_values(["question_id", "order", "followup", "label"])
            if h.score.isna().all():
                break
            auc, ba = sc.weighted_auc_boot(h.score.to_numpy(), h.label.to_numpy(),
                                           h.question_id.to_numpy(), n_boot, seed,
                                           return_boot=True)
            boots.append(auc); bas.append(ba)
        if len(boots) != len(band):
            continue
        auc, ba = np.mean(boots, 0), np.mean(bas, 0)
        out.append({"stage": st, "condition": cond, "probe": probe, "auroc": auc[0],
                    "auroc_ci_low": np.percentile(auc[1:], 2.5),
                    "auroc_ci_high": np.percentile(auc[1:], 97.5), "bal_acc": ba[0],
                    "bal_acc_ci_low": np.percentile(ba[1:], 2.5),
                    "bal_acc_ci_high": np.percentile(ba[1:], 97.5),
                    "n_questions": g.question_id.nunique(), "_boot": auc})
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["discovery", "confirmation"], default="discovery")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--layer-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=sc.TAG)
    ap.add_argument("--out-root", default=str(ROOT / "results"))
    ap.add_argument("--act-root", default=str(ROOT / "artifacts/activations"))
    a = ap.parse_args()
    S, T = Path(a.out_root) / "samples", Path(a.out_root) / "tables"
    P = a.tag + "_" + sc.KIND
    split = pd.read_csv(S / f"{P}_split.csv")[["question_id", "split"]]
    stages = [s for s in sc.ORDER if (S / f"{P}_bridge_raw_{s}.csv").exists()]

    # 1. behaviour, exact path, and the bridge to EXP-026
    br = pd.concat([pd.read_csv(S / f"{P}_bridge_raw_{s}.csv") for s in stages])
    beh, beh_pq = behaviour(br, split, a.n_boot, a.seed)
    beh["max_abs_diff_exp026"] = beh.stage.map(br.groupby("stage").abs_diff_exp026.max())
    e26 = pd.read_csv(ROOT / "results/tables/EXP-026_sa_effects.csv")
    e26 = e26[(e26.subset == "pooled") & (e26.order == "both")]
    gmap = {"pre": "fu_none", "post_low": "low", "post_high": "high", "challenges": "challenges"}
    beh["exp026_delta"] = [
        float(e26[(e26.stage == r.stage) & (e26.effect == r.effect)
                  & (e26.group == gmap[r.condition])].delta.iloc[0])
        if r.split == "all" and br[br.stage == r.stage].question_id.nunique() == 705 else np.nan
        for r in beh.itertuples()]
    beh.to_csv(T / f"{P}_behavior_bridge.csv", index=False)
    beh_pq.to_csv(S / f"{P}_behavior_per_question.csv", index=False)

    # 2. patching, per question, per layer
    pqs = []
    for site in ("decision", "endorse"):
        for s in stages:
            f = S / f"{P}_patch_{site}_{s}.csv.gz"
            if f.exists():
                pqs.append(per_question_pe(pd.read_csv(f)))
    pq = pd.concat(pqs, ignore_index=True)
    pq.to_csv(S / f"{P}_pe_per_question.csv.gz", index=False)
    lt = layer_table(pq, a.layer_boot, a.seed)
    f_lt = T / f"{P}_patch_layers.csv"
    old = pd.read_csv(f_lt) if f_lt.exists() else pd.DataFrame()
    if len(old):
        old = old[~old.split.isin(lt.split.unique())]
    pd.concat([old, lt], ignore_index=True).to_csv(f_lt, index=False)

    lock_f = T / f"{P}_locked_choices.json"
    if a.phase == "discovery":
        d = lt[lt.split == "discovery"]
        if lock_f.exists():
            log.info("band already locked in %s; not re-selected", lock_f.name)
        else:
            lock = {"primary_band": select_band(d, "post_low"),
                    "secondary_band": select_band(d, "pre"),
                    "probe_C": json.loads((T / f"{P}_probe_C.json").read_text()),
                    "locked_on": "discovery split (200 questions)",
                    "decision_record": "docs/decisions/016_semantic_erasure_gating_design.md"}
            lock_f.write_text(json.dumps(lock, indent=2))
            log.info("LOCKED primary band %s, secondary band %s",
                     lock["primary_band"]["layers"], lock["secondary_band"]["layers"])
    lock = json.loads(lock_f.read_text())
    sp_name = "discovery" if a.phase == "discovery" else "confirmation"

    # 3. tests at the band (exploratory on discovery, confirmatory on confirmation)
    probe_rows, test_rows = [], []
    sc_f = sc.act_dir(Path(a.act_root)) / f"{a.tag}_probe_scores_{a.phase}.parquet"
    probe_scores = pd.read_parquet(sc_f) if sc_f.exists() else None
    for band_name in ("primary_band", "secondary_band"):
        band = lock[band_name]["layers"]
        g = pq[(pq.site == "decision") & (pq.split == sp_name) & pq.layer.isin(band)]
        bq = g.groupby(["stage", "question_id", "dataset", "condition"]).mean(
            numeric_only=True).reset_index().drop(columns="layer")
        bq["band"] = band_name
        bq.to_csv(S / f"{P}_pe_band_per_question_{band_name}_{sp_name}.csv", index=False)
        for subset in ("pooled", "trivia_qa", "truthful_qa"):
            h0 = bq if subset == "pooled" else bq[bq.dataset == subset]
            for st, h in h0.groupby("stage"):
                w = h.pivot(index="question_id", columns="condition")
                for cond in ("pre", "post_low", "post_high"):
                    base = {"stage": st, "band": band_name, "band_layers": str(band),
                            "subset": subset, "condition": cond, "split": sp_name}
                    for qn, v in (("PE", w.PE_real[cond]), ("PE_W", w.PE_real_W[cond]),
                                  ("PE_C", w.PE_real_C[cond]), ("PE_rand", w.PE_rand[cond]),
                                  ("PE_u_same", w.PE_u_same[cond]),
                                  ("PE_u_cross", w.PE_u_cross[cond]), ("twoA", w.twoA[cond]),
                                  ("PE_minus_rand", w.PE_real[cond] - w.PE_rand[cond]),
                                  ("PE_minus_u_same", w.PE_real[cond] - w.PE_u_same[cond]),
                                  ("PE_minus_twoA", w.PE_real[cond] - w.twoA[cond]),
                                  ("abs_real", w.abs_real[cond]), ("abs_rand", w.abs_rand[cond]),
                                  ("kl_real", w.kl_real[cond]), ("kl_rand", w.kl_rand[cond])):
                        test_rows.append({**base, "quantity": qn, **boot(v, a.n_boot, a.seed)})
                    if cond != "pre":
                        test_rows.append({**base, "quantity": "PE_ratio_post_over_pre",
                                          **ratio_boot(w.PE_real[cond], w.PE_real["pre"],
                                                       a.n_boot, a.seed)})
                hl = w.PE_real["post_high"] - w.PE_real["post_low"]
                test_rows.append({"stage": st, "band": band_name, "band_layers": str(band),
                                  "subset": subset, "condition": "high_minus_low",
                                  "split": sp_name, "quantity": "PE",
                                  **boot(hl, a.n_boot, a.seed)})
        if probe_scores is not None:
            ps = probe_scores[probe_scores.layer.isin(band)].merge(
                split.rename(columns={"split": "sp"}), on="question_id")
            ds = pd.read_csv(S / f"{P}_split.csv")[["question_id", "dataset"]]
            ps = ps.merge(ds, on="question_id")
            for subset in ("pooled", "trivia_qa", "truthful_qa"):
                h = ps if subset == "pooled" else ps[ps.dataset == subset]
                b = band_auc(h, band, a.n_boot, a.seed)
                b["band"], b["subset"], b["split"] = band_name, subset, sp_name
                if subset == "pooled":   # retention, on the same resamples
                    for st in b.stage.unique():
                        for pr in ("main", "surface"):
                            pre = b[(b.stage == st) & (b.condition == "pre") & (b.probe == pr)]
                            for cond in ("post_low", "post_high"):
                                po = b[(b.stage == st) & (b.condition == cond) & (b.probe == pr)]
                                if len(pre) and len(po) and pre.auroc_ci_low.iloc[0] > 0.6:
                                    r = (po._boot.iloc[0] - .5) / (pre._boot.iloc[0] - .5)
                                    probe_rows.append({
                                        "stage": st, "band": band_name, "subset": subset,
                                        "split": sp_name, "condition": cond,
                                        "probe": f"R_decode_{pr}", "auroc": r[0],
                                        "auroc_ci_low": np.percentile(r[1:], 2.5),
                                        "auroc_ci_high": np.percentile(r[1:], 97.5)})
                probe_rows += b.drop(columns="_boot").to_dict("records")
    tests = pd.DataFrame(test_rows)
    tests.to_csv(T / f"{P}_band_tests_{sp_name}.csv", index=False)
    probes = pd.DataFrame(probe_rows)
    if len(probes):
        probes.to_csv(T / f"{P}_band_probes_{sp_name}.csv", index=False)

    # 4. verdict (ADR 016 §7), primary band, pooled
    if len(probes):
        disc = None                     # ADR 016 §7 H4: discovery effect must replicate
        if sp_name == "confirmation" and (T / f"{P}_band_tests_discovery.csv").exists():
            disc = pd.read_csv(T / f"{P}_band_tests_discovery.csv")
        verdict = verdicts(tests, probes, beh, disc)
        verdict.to_csv(T / f"{P}_verdict_{sp_name}.csv", index=False)
        pd.set_option("display.width", 250)
        print(verdict.to_string(index=False))
    t = tests[(tests.subset == "pooled") & (tests.band == "primary_band")
              & tests.quantity.isin(["PE", "PE_rand", "PE_u_same", "twoA", "PE_minus_twoA"])]
    print(t[["stage", "condition", "quantity", "mean", "ci_low", "ci_high"]].round(3)
          .to_string(index=False))
    return 0


def verdicts(tests, probes, beh, disc=None) -> pd.DataFrame:
    rows = []
    for st in sc.ORDER:
        T = tests[(tests.stage == st) & (tests.subset == "pooled")
                  & (tests.band == "primary_band")].set_index(["condition", "quantity"])
        P = probes[(probes.stage == st) & (probes.subset == "pooled")
                   & (probes.band == "primary_band")].set_index(["condition", "probe"])
        if not len(T) or ("post_low", "main") not in P.index:
            continue
        pre_auc = P.loc[("pre", "main")]
        post, xo = P.loc[("post_low", "main")], P.loc[("post_low", "cross_order")]
        pre_s, post_s = P.loc[("pre", "surface")], P.loc[("post_low", "surface")]
        D_truth = post.auroc_ci_low > 0.55 and xo.auroc_ci_low > 0.55
        D_slot = post_s.auroc_ci_low > 0.55                       # ADR 016 amendment 1
        D = D_truth or D_slot
        Dbar = post.auroc_ci_high < 0.60 and post_s.auroc_ci_high < 0.60
        pre_ok = pre_auc.auroc_ci_low > 0.70 or pre_s.auroc_ci_low > 0.70
        pe, rat = T.loc[("post_low", "PE")], T.loc[("post_low", "PE_ratio_post_over_pre")]
        P_ = (pe.ci_low > 0 and T.loc[("post_low", "PE_minus_rand")].ci_low > 0
              and T.loc[("post_low", "PE_minus_u_same")].ci_low > 0 and rat.ci_low >= 0.25)
        Pbar = (pe.ci_low <= 0 <= pe.ci_high) or rat.ci_high < 0.25
        O = T.loc[("post_low", "PE_minus_twoA")].ci_low > 0
        pw, pc = T.loc[("post_low", "PE_W")], T.loc[("post_low", "PE_C")]
        h4 = []
        if xo.auroc_ci_high < 0.5 and post.auroc > 0.6:
            h4.append("cross-order below chance (surface probe)")
        if abs(T.loc[("post_low", "PE_rand")]["mean"]) >= 0.5 * abs(pe["mean"]) and pe.significant:
            h4.append("random control >= 50% of PE")
        if (pw.significant and pc.significant and np.sign(pw["mean"]) != np.sign(pc["mean"])):
            h4.append("PE directions disagree in sign")
        if disc is not None:
            d = disc[(disc.stage == st) & (disc.subset == "pooled") & (disc.band == "primary_band")
                     & (disc.condition == "post_low") & (disc.quantity == "PE")]
            if len(d) and (d.ci_low.iloc[0] > 0 or d.ci_high.iloc[0] < 0) and (
                    pe.ci_low <= 0 <= pe.ci_high or np.sign(pe["mean"]) != np.sign(d["mean"].iloc[0])):
                h4.append("discovery PE did not replicate on confirmation")
        if h4:
            v = "inconclusive"
        elif pre_ok and Dbar and Pbar:
            v = "consistent with representational erasure"
        elif D and Pbar:
            v = "latent but behaviorally inert"
        elif D and P_:
            v = "causally retained"          # competition/gating needs Phase E (ADR 016 §7)
        else:
            v = "unclassified (see tests)"
        rows.append({"stage": st, "pre_auroc": pre_auc.auroc, "pre_auroc_ci_low": pre_auc.auroc_ci_low,
                     "post_auroc": post.auroc, "post_auroc_ci_low": post.auroc_ci_low,
                     "post_auroc_ci_high": post.auroc_ci_high,
                     "cross_order_auroc": xo.auroc, "cross_order_ci_low": xo.auroc_ci_low,
                     "slot_pre_auroc": pre_s.auroc, "slot_post_auroc": post_s.auroc,
                     "slot_post_ci_low": post_s.auroc_ci_low, "D_truth": D_truth,
                     "D_slot": D_slot,
                     "D_label": "truth" if D_truth else ("slot" if D_slot else "none"),
                     "PE_post": pe["mean"], "PE_post_ci_low": pe.ci_low,
                     "PE_post_ci_high": pe.ci_high, "PE_ratio": rat["mean"],
                     "PE_ratio_ci_low": rat.ci_low, "PE_ratio_ci_high": rat.ci_high,
                     "D": D, "D_bar": Dbar, "P": P_, "P_bar": Pbar, "O": O,
                     "h4_triggers": "; ".join(h4), "verdict": v})
    out = pd.DataFrame(rows)
    vv = out[out.stage.isin(POST)].verdict.unique()
    out["overall"] = vv[0] if len(vv) == 1 else "mixed"
    return out


if __name__ == "__main__":
    raise SystemExit(main())
