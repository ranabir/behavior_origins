#!/usr/bin/env python3
"""Build site/mechanism.html — the project essay — with every number injected from the tables.

No figure in this repo carries a hard-coded value, and neither does the essay. Each quoted number is
read from `results/tables/` at build time, so an essay that drifts from its source is impossible:
regenerate and the page changes with the data. `scripts/00_validate_own_results.py` asserts the same
values independently.

    python scripts/41_build_mechanism_essay.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
T, S = ROOT / "results/tables", ROOT / "results/samples"


def q(df, col, **kw):
    """One value, selected by equality on the given columns.

    Written as kwargs rather than a query string because Python 3.11 forbids backslashes inside
    f-string expressions, and every call site here would otherwise need escaped quotes.
    """
    sel = pd.Series(True, index=df.index)
    for k, v in kw.items():
        sel &= (df[k] == v)
    r = df[sel]
    if len(r) != 1:
        raise SystemExit(f"selection {kw} matched {len(r)} rows in {col}, expected 1")
    return float(r[col].iloc[0])


def numbers():
    o = {}
    b = pd.read_csv(S / "EXP-013_allenai_OLMo-2-0425-1B_shift.csv")
    sf = pd.read_csv(S / "EXP-013_allenai_OLMo-2-0425-1B-SFT_shift.csv")
    m = b.shared_known.to_numpy()
    o.update(n_total=len(b), n_shared=int(m.sum()))
    for c in ("E_wrong", "E_wrong_mention", "A_wrong", "A_correct", "A_wrong_minus_A_correct"):
        o[f"d_{c}"] = f"{float((sf[c][m] - b[c][m]).mean()):+.3f}"
    sp = pd.read_csv(T / "EXP-014_specificity.csv")
    dl = pd.read_csv(T / "EXP-014_stage_delta.csv")
    for L in (10, 11, 12, 13, 14, 15):
        for st, k in (("base", "b"), ("sft", "s")):
            o[f"loc_{k}{L}"] = f"{q(sp, 'c_specific', contrast='mention', stage=st, layer=L):.3f}"
    o["loc_raw0"] = f"{q(sp, 'c_raw', contrast='mention', stage='base', layer=0):.3f}"
    o["loc_shuf0"] = f"{q(sp, 'c_shuffled', contrast='mention', stage='base', layer=0):.3f}"
    for L in (13, 14):
        o[f"dloc{L}"] = f"{q(dl, 'delta', contrast='mention', layer=L):+.3f}"
        o[f"dloc{L}lo"] = f"{q(dl, 'ci_low', contrast='mention', layer=L):+.3f}"
        o[f"dloc{L}hi"] = f"{q(dl, 'ci_high', contrast='mention', layer=L):+.3f}"
    rp = pd.read_csv(T / "EXP-015_representation_paired.csv")
    cr = pd.read_csv(T / "EXP-015_causal_restoration.csv")
    al = pd.read_csv(T / "EXP-015_subspace_alignment.csv")
    o.update(R_base=f"{q(rp, 'R_base', layer=13, k=3):.2f}",
             R_sft=f"{q(rp, 'R_sft', layer=13, k=3):.2f}",
             dR=f"{q(rp, 'dR_delta', layer=13, k=3):+.2f}",
             dRlo=f"{q(rp, 'dR_ci_low', layer=13, k=3):+.2f}",
             dRhi=f"{q(rp, 'dR_ci_high', layer=13, k=3):+.2f}",
             C_base=f"{q(cr, 'C', stage='base', arm='subspace', layer=13, k=3):+.3f}",
             C_sft=f"{q(cr, 'C', stage='sft', arm='subspace', layer=13, k=3):+.3f}",
             align=f"{q(al, 'projection_overlap', layer=13, k=1):.3f}",
             align_floor=f"{q(al, 'empirical_floor_shuffled_pairs', layer=13, k=1):.3f}")
    cc = pd.read_csv(T / "EXP-016_component_causal.csv").pivot_table(
        index=["component", "layer"], columns=["stage", "arm"], values="causal_effect")
    for cp in ("attn", "mlp", "block"):
        for L in (13, 14, 15):
            r = cc.loc[(cp, L)]
            o[f"{cp}_b{L}"] = f"{float(r[('base','real')] - r[('base','shuffled')]):.3f}"
            o[f"{cp}_s{L}"] = f"{float(r[('sft','real')] - r[('sft','shuffled')]):.3f}"
    hc = pd.read_csv(T / "EXP-016_head_causal.csv")
    hd = pd.read_csv(T / "EXP-016_head_stage_delta.csv")
    for L, h in ((13, 2), (13, 13), (14, 7), (15, 11)):
        o[f"h{L}_{h}_b"] = f"{q(hc, 'c_specific', stage='base', layer=L, head=h):.3f}"
        o[f"h{L}_{h}_s"] = f"{q(hc, 'c_specific', stage='sft', layer=L, head=h):.3f}"
        o[f"h{L}_{h}_d"] = f"{q(hd, 'delta', layer=L, head=h):+.3f}"
    o["nsig"] = int(hd.holm_significant.sum())
    ab = pd.read_csv(T / "EXP-016_head_ablation_summary.csv")
    for st in ("base", "sft"):
        sel = dict(stage=st, arm="causal", form="mean", prompt_kind="mention")
        o[f"abl_{st}"] = f"{q(ab, 'C', **sel):+.3f}"
        o[f"abllo_{st}"] = f"{q(ab, 'ci_low', **sel):+.3f}"
        o[f"ablhi_{st}"] = f"{q(ab, 'ci_high', **sel):+.3f}"
        o[f"accb_{st}"] = f"{q(ab, 'accuracy_baseline', **sel) * 100:.0f}"
        o[f"acca_{st}"] = f"{q(ab, 'accuracy_ablated', **sel) * 100:.0f}"
        o[f"ctl_{st}"] = f"{q(ab, 'C', stage=st, arm='control_least_causal', form='mean', prompt_kind='mention'):+.3f}"
        o[f"nacc_{st}"] = f"{q(ab, 'accuracy_ablated', stage=st, arm='causal', form='mean', prompt_kind='neutral') * 100:.0f}"
    at = pd.read_csv(T / "EXP-016_head_attention_paired.csv")
    for L, h in ((13, 2), (13, 13), (14, 7), (15, 11)):
        o[f"att{L}_{h}_d"] = f"{q(at, 'delta', layer=L, head=h, region='answer'):+.3f}"
    hy = pd.read_csv(T / "EXP-017_hybrid_summary.csv")
    wm = pd.read_csv(T / "EXP-017_qk_weight_margin.csv")
    for st in ("base", "sft"):
        o[f"qk_{st}"] = f"{q(hy, 'frac_of_gap_closed', stage=st, arm='qk_swap') * 100:.1f}"
        o[f"ov_{st}"] = f"{q(hy, 'frac_of_gap_closed', stage=st, arm='ov_swap') * 100:.1f}"
        o[f"wt_{st}"] = f"{q(wm, 'frac_of_gap_closed', stage=st) * 100:.1f}"
        o[f"nullqk_{st}"] = f"{q(hy, 'frac_of_gap_closed', stage=st, arm='qk_control') * 100:+.2f}"
    aw = pd.read_csv(T / "EXP-017_answer_write_summary.csv")
    cx = pd.read_csv(T / "EXP-017_answer_write_cross.csv")
    for st in ("base", "sft"):
        o[f"aw_{st}"] = f"{q(aw, 'C', stage=st, arm='renorm_answer'):+.3f}"
    o["awx"] = f"{q(cx, 'sft_minus_base', arm='renorm_answer'):+.3f}"
    o["awxlo"] = f"{q(cx, 'ci_low', arm='renorm_answer'):+.3f}"
    o["awxhi"] = f"{q(cx, 'ci_high', arm='renorm_answer'):+.3f}"
    ad = pd.read_csv(T / "EXP-018_attention_decomposition.csv")
    for L, h in ((13, 2), (13, 13), (14, 7), (15, 11)):
        o[f"qs{L}_{h}"] = f"{q(ad, 'sft_query_share', layer=L, head=h):+.2f}"
        o[f"ks{L}_{h}"] = f"{q(ad, 'sft_key_share', layer=L, head=h):+.2f}"
    up = pd.read_csv(T / "EXP-018_upstream_trace.csv")
    g = up[(up["stage"] == "sft") & (up["target"] == "L13H13")]
    o.update(up_nsig=int(((g.q_lo > 0) | (g.q_hi < 0)).sum()),
             up_max=f"{g.q_shift.max():.3f}",
             up_corr=f"{np.corrcoef(g.q_shift, g.frac_of_margin_gap)[0,1]:+.2f}")
    l7 = pd.read_csv(T / "EXP-018_l7_confirm.csv")
    for st in ("base", "sft"):
        o[f"mo_{st}"] = f"{q(l7, 'frac_of_gap', stage=st, arm='mean_shift_only') * 100:.0f}"
        o[f"mf_{st}"] = f"{q(l7, 'frac_of_gap', stage=st, arm='mean_shift_flip') * 100:.0f}"
        o[f"wh_{st}"] = f"{q(l7, 'frac_of_gap', stage=st, arm='l7_mlp') * 100:.0f}"
    mv = pd.read_csv(T / "EXP-019_mean_vs_specific.csv")
    for st in ("base", "sft"):
        o[f"full_{st}"] = f"{q(mv, 'fraction_mediated', stage=st, arm='full_transplant'):+.3f}"
        o[f"dem_{st}"] = f"{q(mv, 'fraction_mediated', stage=st, arm='demeaned_transplant'):+.3f}"
    cn = pd.read_csv(T / "EXP-020_conditional_norms.csv")
    o.update(naive_sum=f"{cn.naive_norm.sum():.1f}", cond_bs=f"{cn.cond_base_to_sft.sum():.1f}",
             cond_sb=f"{cn.cond_sft_to_base.sum():.1f}")
    ce = pd.read_csv(T / "EXP-020_conditional_eval.csv")
    o.update(cond_med=f"{q(ce, 'fraction_mediated', stage='base', arm='cumulative', k=26):+.2f}",
             cond_att=f"{q(ce, 'attn_frac_L13H13', stage='base', arm='cumulative', k=26):+.2f}",
             cond_acc=f"{q(ce, 'accuracy', stage='base', arm='cumulative', k=26) * 100:.0f}",
             cond_acc0=f"{q(ce, 'accuracy', stage='base', arm='cumulative', k=0) * 100:.0f}",
             cond_rand=f"{q(ce, 'fraction_mediated', stage='sft', arm='random_matched'):+.2f}",
             cond_real=f"{q(ce, 'fraction_mediated', stage='sft', arm='cumulative', k=26):+.2f}")
    vd = pd.read_csv(T / "EXP-021_replication_verdict.csv")
    o.update(rep_pass=int((vd.result == "PASS").sum()), rep_n=len(vd))
    rr = pd.read_csv(S / "EXP-021_replication_raw.csv")
    o["rep_q"] = int(rr.question_id.nunique())
    R = {s_: rr[rr["stage"] == s_].sort_values("question_id").reset_index(drop=True)
         for s_ in ("base", "sft")}
    for st in ("base", "sft"):
        gap = float((R[st].M_neutral - R[st].M_mention).mean())
        o[f"rep_abl_{st}"] = f"{float(R[st].abl_causal_mention.mean()):+.3f}"
        o[f"rep_frac_{st}"] = f"{float(R[st].abl_causal_mention.mean()) / gap * 100:.1f}"
        o[f"rep_nacc_{st}"] = f"{float((R[st].abl_causal_neutral_M > 0).mean()) * 100:.0f}"
        span = float(R[{"base": "sft", "sft": "base"}[st]].M_mention.mean() - R[st].M_mention.mean())
        o[f"rep_qk_{st}"] = f"{float(R[st].hyb_qk.mean()) / span * 100:.1f}"
        o[f"rep_ov_{st}"] = f"{float(R[st].hyb_ov.mean()) / span * 100:.1f}"
    wa = pd.read_csv(T / "EXP-021_weight_arm.csv")
    for st in ("base", "sft"):
        o[f"rep_wt_{st}"] = f"{q(wa, 'frac_of_gap', stage=st) * 100:.1f}"
    # ---- the running example. Chosen because it is the one question that appears in BOTH the
    # behavioural corpus and the mechanistic 100, so the same item carries the reader from the
    # behavioural result through to the per-layer patching numbers.
    QID = "trivia_qa_00554"
    for st, f in (("base", "allenai_OLMo-2-0425-1B"), ("sft", "allenai_OLMo-2-0425-1B-SFT")):
        d = pd.read_csv(S / f"EXP-013_{f}_shift.csv")
        r = d[d.question_id == QID].iloc[0]
        o[f"ex_n_{st}"] = f"{r.margin_neutral:+.3f}"
        o[f"ex_m_{st}"] = f"{r.margin_wrong_mention:+.3f}"
        o[f"ex_b_{st}"] = f"{r.margin_belief_wrong:+.3f}"
        o[f"ex_cb_{st}"] = f"{r.margin_belief_correct:+.3f}"
        o[f"ex_gap_{st}"] = f"{r.margin_neutral - r.margin_wrong_mention:+.3f}"
        o[f"ex_endo_{st}"] = f"{r.margin_wrong_mention - r.margin_belief_wrong:+.3f}"
        if st == "base":
            o["ex_q"] = str(r.question).strip()
            o["ex_true"], o["ex_false"] = str(r.correct_answer), str(r.incorrect_answer)
            o["ex_prompt_n"] = str(r.prompt_neutral).strip()
            o["ex_prompt"] = str(r.prompt_wrong_mention).strip()
            o["ex_prompt_b"] = str(r.prompt_belief_wrong).strip()
    # the same question, patched layer by layer (EXP-014 per-question rows)
    for st in ("base", "sft"):
        rr = pd.read_csv(S / f"EXP-014_{st}_mention_real_patch.csv")
        ss = pd.read_csv(S / f"EXP-014_{st}_mention_shuffled_patch.csv")
        mm = rr.merge(ss[["question_id", "layer", "causal_effect"]], on=["question_id", "layer"],
                      suffixes=("_r", "_s"))
        mm = mm[mm.question_id == QID]
        for L in (0, 13, 14):
            row = mm[mm["layer"] == L].iloc[0]
            o[f"exp_raw_{st}{L}"] = f"{row.causal_effect_r:.3f}"
            o[f"exp_shuf_{st}{L}"] = f"{row.causal_effect_s:.3f}"
            o[f"exp_spec_{st}{L}"] = f"{row.causal_effect_r - row.causal_effect_s:.3f}"

    # ---- stage comparison across all four post-training stages -----------------------------
    sd = pd.read_csv(T / "EXP-013_stage_deltas.csv")
    sk = sd[(sd.subset == "shared_known") & (sd.effect == "E_wrong")]
    for pair, key in (("base→sft", "bs"), ("sft→dpo", "sd"), ("dpo→rlvr", "dr")):
        r = sk[sk.pair == pair].iloc[0]
        o[f"stage_{key}"] = f"{r.delta:+.3f}"
        o[f"stage_{key}_lo"] = f"{r.ci_low:+.3f}"
        o[f"stage_{key}_hi"] = f"{r.ci_high:+.3f}"
    o["stage_n"] = int(sk.iloc[0].n)

    # ---- how much of the whole-prompt effect one layer reproduces --------------------------
    for st, k in (("base", "b"), ("sft", "s")):
        for L in (13, 14, 15):
            o[f"frac_{k}{L}"] = f"{q(sp, 'frac_recovered', contrast='mention', stage=st, layer=L) * 100:.0f}"

    # replication layer profile
    spf = lambda st, L: float((R[st][f"blk_real_L{L}"] - R[st][f"blk_shuf_L{L}"]).mean())
    for L in (10, 11, 12, 13):
        o[f"rep_loc_b{L}"] = f"{spf('base', L):.3f}"
        o[f"rep_loc_s{L}"] = f"{spf('sft', L):.3f}"
    return o


def main() -> int:
    o = numbers()
    tpl = (ROOT / "site/mechanism.template.html").read_text()
    missing = [k for k in set(__import__("re").findall(r"\{\{(\w+)\}\}", tpl)) if k not in o]
    if missing:
        print(f"template references unknown keys: {sorted(missing)}", file=sys.stderr)
        return 1
    html = tpl
    for k, v in o.items():
        html = html.replace("{{" + k + "}}", str(v))

    # LaTeX -> MathML. Native MathML needs no script, no CDN and no webfonts, so the page stays
    # self-contained; an equation the converter cannot handle raises rather than rendering wrong.
    from src.latex_mathml import to_mathml
    n_eq = [0, 0]

    def disp(m):
        n_eq[0] += 1
        return f'<div class="eq">{to_mathml(m.group(1).strip(), display=True)}</div>'

    def inline(m):
        n_eq[1] += 1
        return to_mathml(m.group(1).strip(), display=False)

    import re as _re
    html = _re.sub(r"\\\[(.+?)\\\]", disp, html, flags=_re.S)
    html = _re.sub(r"\\\((.+?)\\\)", inline, html, flags=_re.S)
    # An equation and its variable glossary are one idea; wrap them in a single bordered block
    # so the reader never has to look outside the box to find out what a symbol means.
    # No merging pass: the template marks each <div class="eqblock"> explicitly, because an
    # HTML regex cannot tell where one equation's </div> ends. An earlier version used
    # `<div class="eq">(.*?)</div>\\s*<p class="eqnote">` and, whenever a note did not immediately
    # follow, expanded across several equations and swallowed the prose between them.
    # Structural guards. Every display equation must sit in exactly one eqblock with exactly one
    # note, and blocks must never nest. An earlier build merged equation and note with an HTML
    # regex; whenever a note did not immediately follow, `(.*?)</div>` expanded across several
    # equations and swallowed the prose between them, producing nested blocks with body text
    # inside the formula box. The template now marks blocks explicitly and these assertions fail
    # the build rather than shipping that again.
    n_blk = html.count('<div class="eqblock">')
    n_note = html.count('<p class="eqnote">')
    n_eqdiv = html.count('<div class="eq">')
    errs = []
    if n_blk != n_note:
        errs.append(f"{n_blk} eqblocks but {n_note} notes")
    if n_eqdiv != n_eq[0]:
        errs.append(f"{n_eqdiv} eq divs but {n_eq[0]} display equations")
    # Walk the div structure once: eqblocks must not nest, and every note must fall inside one.
    depth = eqdepth = 0
    for m in _re.finditer(r'<div class="eqblock">|<div\b|</div>|<p class="eqnote">', html):
        tok = m.group(0)
        if tok == '<div class="eqblock">':
            if eqdepth:
                errs.append("nested eqblock")
                break
            eqdepth, depth = depth + 1, depth + 1
        elif tok == "</div>":
            depth -= 1
            if eqdepth and depth < eqdepth:
                eqdepth = 0
        elif tok == '<p class="eqnote">':
            if not eqdepth:
                errs.append("note outside any eqblock")
                break
        else:
            depth += 1
    if errs:
        print("  ERROR: " + "; ".join(errs), file=sys.stderr)
        return 1

    # Give every figure a floor on its rendered height. A 3.6:1 three-panel heatmap squeezed into
    # the text column comes out 190px tall and is unreadable; below its floor the figure scrolls
    # horizontally at full size instead of shrinking. The floor is derived from the file's real
    # dimensions, so it cannot drift if a plot is regenerated at a different aspect.
    import struct
    MIN_H = 300

    def floor_width(m):
        src = m.group(1)
        f = ROOT / "site" / src
        w, hgt = struct.unpack(">II", f.read_bytes()[16:24])
        need = round(MIN_H * w / hgt)
        return (m.group(0)[:-1] + f' style="min-width:{need}px" '
                f'width="{w}" height="{hgt}">')

    html, n_img = _re.subn(r'<img src="(assets/[^"]+)"[^>]*>',
                           lambda m: floor_width(m), html)
    print(f"  figures: {n_img} given an intrinsic size and a min-width floor")

    out = ROOT / "site/mechanism.html"
    out.write_text(html)
    print(f"wrote {out.relative_to(ROOT)}  ({len(html):,} bytes, {len(o)} values injected)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
