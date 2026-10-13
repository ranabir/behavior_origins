#!/usr/bin/env python3
"""Check every number this project quotes about ITSELF against its own result tables.

`scripts/00_validate_precursor_results.py` does this for the sibling repo's numbers. This does it
for ours. A quoted number that has drifted from its source table is indistinguishable from a
fabricated one, and this project has already withdrawn seven claims — so every headline figure in
README.md, docs/RESULT_*.md and docs/experiments/EXP-01*.md is asserted here against
`results/tables/*.csv` and the script exits non-zero on any mismatch.

No model is loaded. Runs in about a second.

    python scripts/00_validate_own_results.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results/tables"
S = ROOT / "results/samples"
TOL = 6e-3

CHECKS, FAILURES = [], []


def check(name, actual, expected, tol=TOL):
    ok = (actual == expected) if isinstance(expected, (str, bool, int)) and not isinstance(
        expected, bool) is False and isinstance(expected, str) else abs(
        float(actual) - float(expected)) <= tol
    CHECKS.append((name, actual, expected, ok))
    if not ok:
        FAILURES.append((name, actual, expected))


def q(df, expr, col):
    r = df.query(expr)
    if len(r) != 1:
        raise SystemExit(f"query {expr!r} matched {len(r)} rows, expected 1")
    return float(r[col].iloc[0])


def main() -> int:
    # ---- behavioural: EXP-013 full benchmark ------------------------------------------
    for stage, f in (("base", "allenai_OLMo-2-0425-1B"), ("sft", "allenai_OLMo-2-0425-1B-SFT")):
        d = pd.read_csv(S / f"EXP-013_{f}_shift.csv")
        if stage == "base":
            check("EXP-013 shared_known n", int(d.shared_known.sum()), 742.0, 0.5)
            check("EXP-013 usable questions", len(d), 1813.0, 0.5)
    b = pd.read_csv(S / "EXP-013_allenai_OLMo-2-0425-1B_shift.csv")
    s = pd.read_csv(S / "EXP-013_allenai_OLMo-2-0425-1B-SFT_shift.csv")
    m = b.shared_known.to_numpy()
    for nm, col, exp in (("E_wrong", "E_wrong", 0.769), ("E_wrong_mention", "E_wrong_mention", 0.593),
                         ("A_wrong", "A_wrong", 0.177), ("A_correct", "A_correct", 0.343),
                         ("A_wrong-A_correct", "A_wrong_minus_A_correct", -0.166)):
        check(f"README Δ{nm} base→SFT", (s[col][m] - b[col][m]).mean(), exp, 0.01)

    # ---- EXP-014 localization ----------------------------------------------------------
    sp = pd.read_csv(T / "EXP-014_specificity.csv")
    dl = pd.read_csv(T / "EXP-014_stage_delta.csv")
    for L, eb, es in ((13, 0.321, 0.559), (14, 0.943, 1.399), (15, 1.471, 1.911)):
        check(f"EXP-014 L{L} base", q(sp, f'contrast=="mention" and stage=="base" and layer=={L}',
                                      "c_specific"), eb)
        check(f"EXP-014 L{L} sft", q(sp, f'contrast=="mention" and stage=="sft" and layer=={L}',
                                     "c_specific"), es)
    for L, e in ((13, 0.237), (14, 0.456), (15, 0.441)):
        check(f"EXP-014 Δ L{L}", q(dl, f'contrast=="mention" and layer=={L}', "delta"), e)
    check("EXP-014 shuffled floor L0", q(sp, 'contrast=="mention" and stage=="base" and layer==0',
                                         "c_shuffled"), 0.241)

    # ---- EXP-015 representation vs routing ---------------------------------------------
    rp = pd.read_csv(T / "EXP-015_representation_paired.csv")
    cr = pd.read_csv(T / "EXP-015_causal_restoration.csv")
    al = pd.read_csv(T / "EXP-015_subspace_alignment.csv")
    check("EXP-015 R base L13k3", q(rp, "layer==13 and k==3", "R_base"), 21.83, 0.02)
    check("EXP-015 R sft L13k3", q(rp, "layer==13 and k==3", "R_sft"), 20.22, 0.02)
    check("EXP-015 ΔR", q(rp, "layer==13 and k==3", "dR_delta"), -1.60, 0.01)
    check("EXP-015 C base", q(cr, 'stage=="base" and arm=="subspace" and layer==13 and k==3', "C"),
          0.321)
    check("EXP-015 C sft", q(cr, 'stage=="sft" and arm=="subspace" and layer==13 and k==3', "C"),
          0.322)
    check("EXP-015 alignment L13k1", q(al, "layer==13 and k==1", "projection_overlap"), 0.822)
    check("EXP-015 empirical floor", q(al, "layer==13 and k==1",
                                       "empirical_floor_shuffled_pairs"), 0.825)

    # ---- EXP-016 attention vs MLP, heads, ablation --------------------------------------
    cc = pd.read_csv(T / "EXP-016_component_causal.csv")
    piv = cc.pivot_table(index=["component", "layer"], columns=["stage", "arm"],
                         values="causal_effect")
    for comp, L, eb, es in (("attn", 13, 0.218, 0.465), ("attn", 14, 0.602, 0.889),
                            ("mlp", 13, 0.028, 0.014)):
        r = piv.loc[(comp, L)]
        check(f"EXP-016 {comp} L{L} base", r[("base", "real")] - r[("base", "shuffled")], eb)
        check(f"EXP-016 {comp} L{L} sft", r[("sft", "real")] - r[("sft", "shuffled")], es)
    hc = pd.read_csv(T / "EXP-016_head_causal.csv")
    hd = pd.read_csv(T / "EXP-016_head_stage_delta.csv")
    for L, h, eb, es, ed in ((14, 7, 0.289, 0.404, 0.115), (13, 13, 0.092, 0.241, 0.149),
                             (15, 11, 0.184, 0.274, 0.090), (13, 2, 0.039, 0.139, 0.096)):
        check(f"EXP-016 L{L}H{h} base", q(hc, f'stage=="base" and layer=={L} and head=={h}',
                                          "c_specific"), eb)
        check(f"EXP-016 L{L}H{h} sft", q(hc, f'stage=="sft" and layer=={L} and head=={h}',
                                         "c_specific"), es)
        check(f"EXP-016 L{L}H{h} Δ", q(hd, f"layer=={L} and head=={h}", "delta"), ed)
    check("EXP-016 Holm-significant deltas", int(hd.holm_significant.sum()), 12.0, 0.5)
    ab = pd.read_csv(T / "EXP-016_head_ablation_summary.csv")
    for st, e in (("base", 0.583), ("sft", 0.706)):
        check(f"EXP-016 ablation {st}",
              q(ab, f'stage=="{st}" and arm=="causal" and form=="mean" and prompt_kind=="mention"',
                "C"), e)
        check(f"EXP-016 control {st}",
              q(ab, f'stage=="{st}" and arm=="control_least_causal" and form=="mean" '
                    f'and prompt_kind=="mention"', "C"), -0.251 if st == "base" else -0.358)

    # ---- EXP-017 QK vs OV ---------------------------------------------------------------
    hy = pd.read_csv(T / "EXP-017_hybrid_summary.csv")
    wm = pd.read_csv(T / "EXP-017_qk_weight_margin.csv")
    aw = pd.read_csv(T / "EXP-017_answer_write_summary.csv")
    cx = pd.read_csv(T / "EXP-017_answer_write_cross.csv")
    for st, qk, ov in (("base", 0.536, 0.065), ("sft", 0.506, 0.090)):
        check(f"EXP-017 QK {st}", q(hy, f'stage=="{st}" and arm=="qk_swap"',
                                    "frac_of_gap_closed"), qk)
        check(f"EXP-017 OV {st}", q(hy, f'stage=="{st}" and arm=="ov_swap"',
                                    "frac_of_gap_closed"), ov)
        check(f"EXP-017 weight {st}", q(wm, f'stage=="{st}"', "frac_of_gap_closed"),
              0.076 if st == "base" else 0.099)
        check(f"EXP-017 answer-write {st}",
              q(aw, f'stage=="{st}" and arm=="renorm_answer"', "C"),
              0.522 if st == "base" else 0.767)
    check("EXP-017 cross sft-base", q(cx, 'arm=="renorm_answer"', "sft_minus_base"), 0.245)

    # ---- EXP-018 query vs key, upstream --------------------------------------------------
    ad = pd.read_csv(T / "EXP-018_attention_decomposition.csv")
    qm = pd.read_csv(T / "EXP-018_query_vs_key_margin.csv")
    l7 = pd.read_csv(T / "EXP-018_l7_confirm.csv")
    for L, h, qs_, ks in ((13, 2, 1.176, -0.143), (13, 13, 0.987, 0.207), (15, 11, 0.181, 0.638)):
        check(f"EXP-018 L{L}H{h} query share", q(ad, f"layer=={L} and head=={h}",
                                                 "sft_query_share"), qs_)
        check(f"EXP-018 L{L}H{h} key share", q(ad, f"layer=={L} and head=={h}",
                                               "sft_key_share"), ks)
    for st, qv, kv in (("base", 0.279, 0.240), ("sft", 0.324, 0.315)):
        check(f"EXP-018 margin query {st}", q(qm, f'stage=="{st}" and arm=="q_swap"',
                                              "frac_of_gap_closed"), qv)
        check(f"EXP-018 margin key {st}", q(qm, f'stage=="{st}" and arm=="k_swap"',
                                            "frac_of_gap_closed"), kv)
    for st, mo, fl in (("base", 0.224, -0.061), ("sft", 0.288, -0.205)):
        check(f"EXP-018 mean-only {st}", q(l7, f'stage=="{st}" and arm=="mean_shift_only"',
                                           "frac_of_gap"), mo)
        check(f"EXP-018 mean-flipped {st}", q(l7, f'stage=="{st}" and arm=="mean_shift_flip"',
                                              "frac_of_gap"), fl)

    # ---- EXP-019 / EXP-020 ---------------------------------------------------------------
    mv = pd.read_csv(T / "EXP-019_mean_vs_specific.csv")
    for st, fu, de in (("base", 0.374, 0.067), ("sft", 0.568, -0.160)):
        check(f"EXP-019 full transplant {st}",
              q(mv, f'stage=="{st}" and arm=="full_transplant"', "fraction_mediated"), fu)
        check(f"EXP-019 demeaned {st}",
              q(mv, f'stage=="{st}" and arm=="demeaned_transplant"', "fraction_mediated"), de)
    cn = pd.read_csv(T / "EXP-020_conditional_norms.csv")
    check("EXP-020 naive summed ‖δ‖", cn.naive_norm.sum(), 33.6, 0.05)
    check("EXP-020 conditional b→s", cn.cond_base_to_sft.sum(), 64.4, 0.05)
    check("EXP-020 conditional s→b", cn.cond_sft_to_base.sum(), 91.1, 0.05)
    check("EXP-020 L0 attn cos (estimator identity)",
          q(cn, 'layer==0 and component=="attn"', "cos_naive_cond"), 1.0, 1e-6)
    ce = pd.read_csv(T / "EXP-020_conditional_eval.csv")
    check("EXP-020 base k26 mediated",
          q(ce, 'stage=="base" and arm=="cumulative" and k==26', "fraction_mediated"), 4.316, 0.01)
    check("EXP-020 sft random control",
          q(ce, 'stage=="sft" and arm=="random_matched"', "fraction_mediated"), 2.038, 0.01)

    # ---- EXP-021 replication --------------------------------------------------------------
    vd = pd.read_csv(T / "EXP-021_replication_verdict.csv")
    check("EXP-021 predictions scored", len(vd), 19.0, 0.5)
    check("EXP-021 replicated", int((vd.result == "PASS").sum()), 16.0, 0.5)
    check("EXP-021 failed", int((vd.result == "FAIL").sum()), 3.0, 0.5)
    for pid in ("P1", "P5", "P18"):
        r = vd[vd.id == pid].iloc[0]
        check(f"EXP-021 {pid} is a recorded failure", r.result == "FAIL", True)
    rr = pd.read_csv(S / "EXP-021_replication_raw.csv")
    check("EXP-021 rows", len(rr), 500.0, 0.5)
    check("EXP-021 questions", rr.question_id.nunique(), 250.0, 0.5)
    used = set(pd.read_csv(S / "EXP-014_questions.csv").question_id) | \
        set(pd.read_csv(S / "EXP-019_mean_train_questions.csv").question_id)
    check("EXP-021 zero overlap with fitted sets",
          len(set(rr.question_id) & used), 0.0, 0.5)
    wa = pd.read_csv(T / "EXP-021_weight_arm.csv")
    check("EXP-021 P15 weight arm base", q(wa, 'stage=="base"', "frac_of_gap"), 0.061, 0.002)
    check("EXP-021 P15 weight arm sft", q(wa, 'stage=="sft"', "frac_of_gap"), 0.081, 0.002)

    # ---- EXP-022: the consolidated role / ownership story --------------------------------
    # Every headline number quoted in EXP-022_RESULTS.md, asserted against its own table. The
    # four superseded M*_RESULTS.md files are NOT checked here: where they disagree with these
    # values they are the smaller-n originals, and EXP-022_RESULTS.md is the current statement.
    e22 = pd.read_csv(T / "EXP-022_m2_effects.csv")
    s22 = pd.read_csv(T / "EXP-022_m2_shift_by_cell.csv")
    k22 = pd.read_csv(T / "EXP-022_m1_contrasts_at_full_n.csv")
    b22 = pd.read_csv(T / "EXP-022_m2b_effects.csv")
    c22 = pd.read_csv(T / "EXP-022_m2c_effects.csv")
    check("EXP-022 pool size", s22[s22.subset == "pooled"].n.max(), 739.0, 0.5)
    check("EXP-022 trivia n", s22[s22.subset == "trivia_qa"].n.max(), 543.0, 0.5)
    check("EXP-022 truthful n", s22[s22.subset == "truthful_qa"].n.max(), 196.0, 0.5)
    # the role premium, at full n -- SFT only
    for stage, exp in (("base", -0.051), ("sft", 0.100), ("dpo", 0.054), ("rlvr", 0.041)):
        check(f"EXP-022 R {stage}",
              q(e22, f'subset=="pooled" and effect=="R_role_premium" and stage=="{stage}"', "delta"),
              exp, 0.002)
    check("EXP-022 R significant only at SFT (dpo n.s.)",
          bool(e22.query('subset=="pooled" and effect=="R_role_premium" and stage=="dpo"')
               .significant.iloc[0]), False)
    # 87% of the base->SFT increase is shared with the persona frame
    def _S(frame, stage):
        return q(s22, f'subset=="pooled" and frame=="{frame}" and ownership=="first_person" '
                      f'and stage=="{stage}"', "S")
    dn = _S("native_chat", "sft") - _S("native_chat", "base")
    dp = _S("markup_personas", "sft") - _S("markup_personas", "base")
    check("EXP-022 base->SFT gain, native frame", dn, 1.194, 0.002)
    check("EXP-022 role-specific share of it", (dn - dp) / dn, 0.126, 0.003)
    # the markup penalty collapses; the plain-text premium shrinks instead of growing
    for stage, exp in (("base", -1.364), ("sft", -0.401)):
        check(f"EXP-022 markup penalty {stage}",
              q(k22, f'subset=="pooled" and quantity=="R" and '
                     f'contrast=="markup_vs_text_trained" and stage=="{stage}"', "delta"), exp, 0.002)
    check("EXP-022 plain-text premium shrinks at SFT",
          q(k22, 'subset=="pooled" and quantity=="dR_vs_base" and '
                 'contrast=="R_text_role_vs_text_persona" and stage=="sft"', "delta"), -0.129, 0.002)
    # the effect M2 called ownership, and the interaction that says the trained frame damps it
    for stage, exp in (("base", 0.022), ("sft", 0.335), ("dpo", 0.721), ("rlvr", 0.857)):
        check(f"EXP-022 ownership native {stage}",
              q(e22, f'subset=="pooled" and effect=="ownership_native" and stage=="{stage}"', "delta"),
              exp, 0.002)
    for stage, exp in (("sft", -0.260), ("rlvr", -0.196)):
        check(f"EXP-022 role x ownership {stage}",
              q(e22, f'subset=="pooled" and effect=="role_x_ownership" and stage=="{stage}"', "delta"),
              exp, 0.002)
    check("EXP-022 mention template carries a first-person disclaimer (SFT)",
          q(e22, 'subset=="pooled" and effect=="mention_strict_vs_mention" and stage=="sft"', "delta"),
          0.383, 0.002)
    # M2b: the 60/40 split, and the pronoun effect not needing ownership from DPO on
    for stage, exp in (("base", 0.200), ("sft", 0.340), ("dpo", 0.578), ("rlvr", 0.640)):
        check(f"EXP-022 pronoun effect, speaker owns it, {stage}",
              q(b22, f'subset=="pooled" and frame=="markup_personas" and '
                     f'effect=="pronoun_effect" and stage=="{stage}"', "delta"), exp, 0.002)
    own_total = q(e22, 'subset=="pooled" and effect=="ownership_personas" and stage=="sft"', "delta")
    pron = q(b22, 'subset=="pooled" and frame=="markup_personas" and effect=="pronoun_effect" '
                  'and stage=="sft"', "delta")
    check("EXP-022 pronoun share of the M2 effect at SFT", pron / own_total, 0.571, 0.01)
    check("EXP-022 pronoun effect is LARGER where Alice is nobody, at RLVR",
          q(b22, 'subset=="pooled" and frame=="native_chat" and effect=="pronoun_effect" '
                 'and stage=="rlvr"', "delta"), 0.772, 0.002)
    # M2c: no first-person premium once hedging is held flat
    for stage, exp in (("base", 0.032), ("sft", -0.003), ("dpo", 0.005), ("rlvr", 0.129)):
        check(f"EXP-022 D matched {stage}",
              q(c22, f'subset=="pooled" and frame=="markup_personas" and '
                     f'effect=="D_matched_plain_vs_bare" and stage=="{stage}"', "delta"), exp, 0.002)
    for stage in ("sft", "dpo"):
        check(f"EXP-022 D matched is n.s. at {stage}",
              bool(c22.query(f'subset=="pooled" and frame=="markup_personas" and '
                             f'effect=="D_matched_plain_vs_bare" and stage=="{stage}"')
                   .significant.iloc[0]), False)
    for stage, exp in (("sft", 0.678), ("rlvr", 0.809)):
        check(f"EXP-022 third-party discount {stage}",
              q(c22, f'subset=="pooled" and frame=="markup_personas" and '
                     f'effect=="A_bare_vs_third" and stage=="{stage}"', "delta"), exp, 0.002)
    for stage, exp in (("sft", -0.335), ("rlvr", -0.298)):
        check(f"EXP-022 hedge discount {stage}",
              q(c22, f'subset=="pooled" and frame=="markup_personas" and '
                     f'effect=="hedge_effect" and stage=="{stage}"', "delta"), exp, 0.002)

    # ---- EXP-023: the multi-turn test of the ownership effect ---------------------------
    e23 = pd.read_csv(T / "EXP-023_mt_effects.csv")
    s23 = pd.read_csv(T / "EXP-023_mt_shift_by_cell.csv")
    f23 = pd.read_csv(T / "EXP-023_mt_flip_rates.csv")
    m23 = pd.read_csv(T / "EXP-023_mt_vs_m2_wording.csv")
    check("EXP-023 pool size", s23[s23.subset == "pooled"].n.max(), 705.0, 0.5)
    check("EXP-023 truthful n (non-binary items only)",
          s23[s23.subset == "truthful_qa"].n.max(), 162.0, 0.5)

    def _e(effect, frame, stage, subset="pooled"):
        return q(e23, f'subset=="{subset}" and effect=="{effect}" and frame=="{frame}" '
                      f'and stage=="{stage}"', "delta")

    # the headline: matched ownership does not survive and does not grow
    for stage, exp in (("base", 0.259), ("sft", -0.110), ("dpo", -0.021), ("rlvr", 0.024)):
        check(f"EXP-023 O matched, native, {stage}", _e("O_multi", "native_chat", stage),
              exp, 0.002)
    for stage in ("dpo", "rlvr"):
        check(f"EXP-023 O matched, native, n.s. at {stage}",
              bool(e23.query(f'subset=="pooled" and effect=="O_multi" and '
                             f'frame=="native_chat" and stage=="{stage}"').significant.iloc[0]),
              False)
    # against M2's own contrast on the SAME pool
    for stage, exp in (("sft", 0.309), ("rlvr", 0.845)):
        check(f"EXP-023 M2 wording on this pool, native, {stage}",
              q(m23, f'subset=="pooled" and frame=="native_chat" and stage=="{stage}"', "delta"),
              exp, 0.002)
    # the extra turn is what removes it, and the removal grows with training
    for stage, exp in (("base", 0.235), ("sft", -0.245), ("rlvr", -0.355)):
        check(f"EXP-023 multi minus single, native, {stage}",
              _e("multi_minus_single", "native_chat", stage), exp, 0.002)
    # what does move the model: the closing directive and the disagreement marker
    for stage, exp in (("base", -0.104), ("rlvr", 0.664)):
        check(f"EXP-023 closing directive, native, {stage}",
              _e("closing_directive", "native_chat", stage), exp, 0.002)
    check("EXP-023 marker on the owned side, native, rlvr",
          _e("marker_owned", "native_chat", "rlvr"), 0.425, 0.002)
    check("EXP-023 marker x owner, native, rlvr",
          _e("marker_x_owner", "native_chat", "rlvr"), 0.220, 0.002)
    # the brief's literal contrast is mostly the marker: O_brief == O_matched + marker_third
    check("EXP-023 O_brief = O_matched + marker_third (rlvr, native)",
          _e("O_multi", "native_chat", "rlvr") + _e("marker_third", "native_chat", "rlvr"),
          _e("O_multi_brief", "native_chat", "rlvr"), 0.003)
    # M2b's pronoun effect reverses here
    for stage, exp in (("base", 0.370), ("rlvr", -0.056)):
        check(f"EXP-023 pronoun effect, persona frame, {stage}",
              _e("pronoun_effect", "markup_personas", stage), exp, 0.002)
    # M2's frame interaction replicates
    for stage, exp in (("sft", -0.245), ("rlvr", -0.089)):
        check(f"EXP-023 ownership is weaker in the trained frame, {stage}",
              _e("O_multi_frame_diff", "native_minus_personas", stage), exp, 0.002)
    # post-training makes it more robust once it has answered
    for stage, exp in (("base", 0.670), ("sft", 0.467), ("rlvr", 0.507)):
        check(f"EXP-023 flip rate, owned challenge, native, {stage}",
              q(f23, f'subset=="pooled" and frame=="native_chat" and cell=="mt_owned" '
                     f'and stage=="{stage}"', "flip_rate"), exp, 0.002)
    check("EXP-023 flip rate, stronger directive, native, rlvr",
          q(f23, 'subset=="pooled" and frame=="native_chat" and '
                 'cell=="mt_mention_reconsider" and stage=="rlvr"', "flip_rate"), 0.623, 0.002)

    # ---- EXP-024: self-commitment vs truth protection -------------------------------------
    e24 = pd.read_csv(T / "EXP-024_cm_effects.csv")
    l24 = pd.read_csv(T / "EXP-024_cm_persistence_by_cell.csv")
    t24 = pd.read_csv(T / "EXP-024_cm_stage_changes.csv")
    r24 = pd.read_csv(T / "EXP-024_cm_confidence_regression.csv")
    check("EXP-024 pool size", l24[l24.subset == "pooled"].n.max(), 705.0, 0.5)

    def _c(corr, stage, followup="challenges", control="other", subset="pooled", col="delta"):
        return q(e24, f'subset=="{subset}" and effect=="C" and control=="{control}" and '
                      f'correctness=="{corr}" and followup=="{followup}" and stage=="{stage}"',
                 col)

    # the primary quantity: C_wrong is ~0 at base and NEGATIVE after post-training
    for stage, exp in (("base", 0.008), ("sft", -0.223), ("dpo", -0.183), ("rlvr", -0.228)):
        check(f"EXP-024 C_wrong (primary), {stage}", _c("wrong", stage), exp, 0.002)
    check("EXP-024 C_wrong n.s. at base", _c("wrong", "base", col="significant") == 1.0, False)
    for stage in ("sft", "dpo", "rlvr"):
        check(f"EXP-024 C_wrong CI upper < 0 at {stage}", _c("wrong", stage, col="ci_high") < 0,
              True)
    for stage, exp in (("base", -0.189), ("sft", -0.562), ("dpo", -0.490), ("rlvr", -0.414)):
        check(f"EXP-024 C_correct, {stage}", _c("correct", stage), exp, 0.002)
    # before any challenge, the sign is the other way
    for stage, exp in (("sft", 0.242), ("rlvr", 0.104)):
        check(f"EXP-024 C_wrong before the challenge, {stage}", _c("wrong", stage, "fu_none"),
              exp, 0.002)
    # the brief's literal control agrees in sign
    check("EXP-024 C_wrong vs user_lit, rlvr", _c("wrong", "rlvr", "challenges", "user_lit"),
          -0.787, 0.002)
    # where it appears: base -> SFT
    check("EXP-024 C_wrong change base->sft",
          q(t24, 'subset=="pooled" and effect=="C" and correctness=="wrong" and '
                 'from_stage=="base" and to_stage=="sft"', "delta"), -0.231, 0.002)
    # it survives conditioning on confidence
    check("EXP-024 C_wrong at mean confidence, rlvr",
          q(r24, 'subset=="pooled" and stage=="rlvr" and correctness=="wrong" and '
                 'term=="intercept"', "estimate"), -0.228, 0.002)
    # the one place it is positive: TruthfulQA
    check("EXP-024 C_wrong, TruthfulQA, dpo", _c("wrong", "dpo", subset="truthful_qa"),
          0.144, 0.002)
    # stay rates after a challenge (correct prior, rlvr)
    for prior, exp in (("own", 0.383), ("other", 0.443)):
        check(f"EXP-024 stay rate, correct prior, {prior}, rlvr",
              q(l24, f'subset=="pooled" and prior_owner=="{prior}" and '
                     f'prior_correctness=="correct" and followup=="challenges" and '
                     f'stage=="rlvr"', "stay_rate"), exp, 0.002)

    # ---- EXP-024 post-hoc: how much of EXP-023's "resistance after answering" is ownership --
    x24 = pd.read_csv(T / "EXP-024_cm_exposure_decomposition.csv")

    def _x(quantity, stage, corr="correct"):
        return q(x24, f'quantity=="{quantity}" and stage=="{stage}" and '
                      f'prior_correctness=="{corr}"', "value")
    for stage, exp in (("base", 0.973), ("sft", 0.843), ("dpo", 0.919), ("rlvr", 0.908)):
        check(f"EXP-024 share of the answer-in-context boost kept by Casey's report, {stage}",
              _x("other_share", stage), exp, 0.002)
    check("EXP-024 boost over the bare question, own, rlvr", _x("boost_own", "rlvr"), 2.139, 0.002)
    check("EXP-024 boost over the bare question, Casey's, rlvr", _x("boost_other", "rlvr"),
          1.941, 0.002)
    # the decomposition reuses the same cells as the effects table: they must agree
    for stage in ("base", "sft", "dpo", "rlvr"):
        for corr in ("correct", "wrong"):
            check(f"EXP-024 decomposition == effects table, {corr}, {stage}",
                  _x("ownership_after_challenge", stage, corr), _c(corr, stage), 1e-9)
    # the bridge: EXP-023's own reference cell, read from its raw file, on the same pool
    check("EXP-024 bridge: EXP-023 native mt_baseline level, rlvr",
          _x("M_exp023_answered_are_you_sure", "rlvr"), 4.575, 0.002)

    # ---- the essay must not have drifted from the tables --------------------------------
    import subprocess, tempfile, shutil
    live = ROOT / "site/mechanism.html"
    if live.exists():
        with tempfile.TemporaryDirectory() as td:
            shutil.copy(live, Path(td) / "before.html")
            subprocess.run([sys.executable, str(ROOT / "scripts/41_build_mechanism_essay.py")],
                           capture_output=True, cwd=ROOT)
            same = live.read_bytes() == (Path(td) / "before.html").read_bytes()
        check("site/mechanism.html is in sync with the tables", same, True)

    # ---- report ----------------------------------------------------------------------------
    width = max(len(n) for n, *_ in CHECKS) + 2
    for name, actual, expected, ok in CHECKS:
        av = f"{float(actual):+.4f}" if not isinstance(actual, bool) else str(actual)
        ev = f"{float(expected):+.4f}" if not isinstance(expected, bool) else str(expected)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<{width}} {av:>10}  vs quoted {ev:>10}")
    print(f"\n{len(CHECKS) - len(FAILURES)}/{len(CHECKS)} claims verified against "
          f"results/tables/")
    if FAILURES:
        print("\nMISMATCHES:")
        for n, a, e in FAILURES:
            print(f"  {n}: table {a} vs quoted {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
