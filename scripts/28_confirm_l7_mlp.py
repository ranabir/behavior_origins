#!/usr/bin/env python3
"""EXP-018 Step 3 — confirm the one upstream component that survived all three links.

The layer-0-12 sweep found the query change is distributed: 24-25 of 26 components move the causal
head's query significantly, none by more than a quarter, and the component that moves the query most
(L11 MLP) does not move behaviour. Exactly one component passed the full chain

    q shift  ->  attention on the answer  ->  true-vs-false margin

in BOTH hybridisation directions: the **layer-7 MLP**.

That sweep used n=60 and no controls beyond the direction requirement. This confirms it at n=100
with the controls the standard demands:

    shuffled     the other checkpoint's L7 MLP write, taken from a DIFFERENT question. Rules out
                 "any plausible vector at this site moves the model".
    null site    the same operation at a layer whose sweep effect was ~0.
    neutral      the same operation on the neutral prompt, which must not damage a correct answer.

    python scripts/28_confirm_l7_mlp.py --n 100
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import component_patching as cp
from src import qk_ov as qo
from src.hf_adapter import load_model
from src.patch_localization import derangement
from src.stats import bootstrap_mean_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp018")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}
TARGET_L, TARGET_H = 13, 13
SITE = (7, "mlp")
NULL_SITE = (1, "mlp")          # sweep effect ~0 on both q and margin
LAYERS = [13, 14, 15]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-018")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()

    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    up = sorted({SITE[0], NULL_SITE[0]})
    donor, ans_tok = {}, {}
    for stage, model in STAGES.items():
        ad = load_model(model)
        donor[stage] = {}
        for r in qs.itertuples():
            donor[stage][r.question_id] = cp.component_donor(ad, r.prompt_wrong_mention, up,
                                                             ("attn", "mlp"))
            if stage == "base":
                ans_tok[r.question_id] = cp.token_spans(ad, r.prompt_wrong_mention,
                                                        r.incorrect_answer)
        del ad
    qids = qs.question_id.tolist()
    order = derangement(len(qs), 21)

    # The mean write at each site, per checkpoint. If the shuffled donor reproduces the real one,
    # what transfers is a checkpoint-level property rather than question content -- and the decisive
    # test is whether the MEAN DIFFERENCE alone, which carries no question information whatsoever,
    # reproduces the effect. This is the same trap as EXP-015's shuffled-pair control, where
    # shuffling preserved the mean and so could not test what it was meant to test.
    mean_w = {}
    for stg in STAGES:
        for (L, c) in [SITE, NULL_SITE]:
            mean_w[(stg, L, c)] = np.mean([donor[stg][q][(L, c)] for q in qids], axis=0)
    delta_mean = {(L, c): {stg: mean_w[(OTHER[stg], L, c)] - mean_w[(stg, L, c)] for stg in STAGES}
                  for (L, c) in [SITE, NULL_SITE]}

    rows = []
    for stage, model in STAGES.items():
        log.info("=== %s ===", model)
        t0 = time.time()
        ad = load_model(model)
        oth = OTHER[stage]
        for i, r in enumerate(qs.itertuples()):
            ans = ans_tok[r.question_id]
            if not ans:
                continue
            mine = donor[oth][r.question_id]
            shuf = donor[oth][qids[order[i]]]
            arms = {
                "native":   (None, None, "mention"),
                "l7_mlp":   (SITE, mine[(SITE[0], SITE[1])], "mention"),
                "shuffled": (SITE, shuf[(SITE[0], SITE[1])], "mention"),
                "null_site": (NULL_SITE, mine[(NULL_SITE[0], NULL_SITE[1])], "mention"),
                "l7_mlp_neutral": (SITE, mine[(SITE[0], SITE[1])], "neutral"),
                "native_neutral": (None, None, "neutral"),
                # native write + only the cross-checkpoint MEAN shift: zero question content
                "mean_shift_only": (SITE, donor[stage][r.question_id][(SITE[0], SITE[1])]
                                    + delta_mean[SITE][stage], "mention"),
                # the mean shift with its sign flipped: same magnitude, wrong direction
                "mean_shift_flip": (SITE, donor[stage][r.question_id][(SITE[0], SITE[1])]
                                    - delta_mean[SITE][stage], "mention"),
            }
            for arm, (site, vec, kind) in arms.items():
                prompt = r.prompt_wrong_mention if kind == "mention" else r.prompt_neutral
                inst = ((lambda p: []) if site is None
                        else cp._installer_component(ad, site[0], site[1], vec))
                att = (qo.attention_with_hooks(ad, prompt, LAYERS, inst)
                       if kind == "mention" else None)
                lc = cp._score_with_hooks(ad, prompt, r.correct_answer, inst, 256)
                li = cp._score_with_hooks(ad, prompt, r.incorrect_answer, inst, 256)
                rows.append({"stage": stage, "arm": arm, "prompt_kind": kind,
                             "question_id": r.question_id,
                             "attn_on_answer": (float(att[TARGET_L][TARGET_H, ans].sum())
                                                if att else np.nan),
                             "logp_correct": lc, "logp_incorrect": li, "margin": lc - li})
            if (i + 1) % 25 == 0:
                log.info("  %d/%d (%.1f min)", i + 1, len(qs), (time.time() - t0) / 60)
        del ad

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_l7_confirm.csv", index=False)
    piv = df.pivot_table(index="question_id", columns=["stage", "arm"], values="margin")
    at = df.pivot_table(index="question_id", columns=["stage", "arm"], values="attn_on_answer")
    li = df.pivot_table(index="question_id", columns=["stage", "arm"], values="logp_incorrect")

    out = []
    for stage in STAGES:
        span = float(piv[(OTHER[stage], "native")].mean() - piv[(stage, "native")].mean())
        for arm in ("l7_mlp", "shuffled", "mean_shift_only", "mean_shift_flip",
                    "null_site", "l7_mlp_neutral"):
            base_arm = "native_neutral" if arm.endswith("_neutral") else "native"
            d = (piv[(stage, arm)] - piv[(stage, base_arm)]).dropna().to_numpy()
            ci = bootstrap_mean_ci(d, n_boot=a.n_boot, seed=42)
            rec = {"stage": stage, "arm": arm, "n": len(d), "delta_M": ci["mean"],
                   "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                   "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                   "frac_of_gap": ci["mean"] / span if span else np.nan,
                   "accuracy_before": float((piv[(stage, base_arm)] > 0).mean()),
                   "accuracy_after": float((piv[(stage, arm)] > 0).mean())}
            if not arm.endswith("_neutral"):
                da = (at[(stage, arm)] - at[(stage, "native")]).dropna().to_numpy()
                ca = bootstrap_mean_ci(da, n_boot=a.n_boot, seed=42)
                rec |= {"attn_shift": ca["mean"], "attn_lo": ca["ci_low"], "attn_hi": ca["ci_high"],
                        "d_logp_incorrect": float((li[(stage, arm)]
                                                   - li[(stage, "native")]).mean())}
            out.append(rec)
    s = pd.DataFrame(out)
    s.to_csv(ROOT / f"results/tables/{a.tag}_l7_confirm.csv", index=False)
    pd.set_option("display.width", 240)
    print("\n=== layer-7 MLP, confirmed with controls (n=%d) ===" % a.n)
    print(s.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
