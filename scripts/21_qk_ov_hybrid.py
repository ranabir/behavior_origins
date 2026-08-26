#!/usr/bin/env python3
"""EXP-017 — QK vs OV for the four causal heads.

Recombines one checkpoint's attention pattern with the other's value vectors, in situ, using the
exact identity head_out = sum_t a_t v_t (verified per run). Weights are never swapped: the causal
heads are 99.3-99.8% weight-identical between checkpoints and *less* changed than their neighbours,
so a weight swap would answer a different question. See src/qk_ov.py.

Primary arm is QK-swap (transfers only a probability distribution). OV-swap transfers residual-space
activations across checkpoints and is corroboration only.

    python scripts/21_qk_ov_hybrid.py --n 100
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
log = logging.getLogger("exp017")
ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT"}
OTHER = {"base": "sft", "sft": "base"}
CAUSAL = [(13, 2), (13, 13), (14, 7), (15, 11)]
# NULL controls: |stage delta| <= 0.0006 and per-checkpoint causal effect ~0. The first attempt at
# this used the "least causal" heads, which selected the three with significantly NEGATIVE stage
# deltas -- anti-causal heads, not null ones. They are kept as a separate labelled arm because the
# direction of their swap effect follows the sign of their own delta, which is a useful check.
CONTROL = [(13, 0), (14, 11), (15, 12), (15, 2)]
ANTI = [(13, 6), (13, 5), (14, 3), (15, 3)]
LAYERS = [13, 14, 15]


def spec_of(heads):
    d = {}
    for L, h in heads:
        d.setdefault(L, []).append(h)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="EXP-017")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()

    qs = pd.read_csv(ROOT / "results/samples/EXP-014_questions.csv").head(a.n)
    log.info("%d questions; causal heads %s", len(qs), CAUSAL)
    meta = {"experiment": a.tag, "n": len(qs), "causal_heads": CAUSAL,
            "null_control_heads": CONTROL, "anti_causal_heads": ANTI,
            "conventions": qo.CONVENTIONS}

    # ---- pass 1: both checkpoints' QK and OV state on the mention prompt -----------------
    state = {}
    for stage, model in STAGES.items():
        log.info("=== extracting %s ===", model)
        adapter = load_model(model)
        # tokenization must agree position-for-position or a positional transfer is meaningless
        bad = [r.question_id for r in qs.itertuples()
               if adapter.tokenizer.encode(r.prompt_wrong_mention) !=
               state.get("_tok", {}).get(r.question_id, adapter.tokenizer.encode(r.prompt_wrong_mention))]
        state.setdefault("_tok", {}).update(
            {r.question_id: adapter.tokenizer.encode(r.prompt_wrong_mention) for r in qs.itertuples()})
        if bad:
            log.error("tokenization differs between checkpoints for %d prompts", len(bad))
            return 1
        st, errs = {}, []
        for i, r in enumerate(qs.itertuples()):
            s = qo.qk_ov_state(adapter, r.prompt_wrong_mention, LAYERS)
            errs.append(max(qo.reconstruction_error(s).values()))
            st[r.question_id] = {
                "attn": {L: s["attn"][L] for L in LAYERS},
                "values": {L: s["values"][L] for L in LAYERS},
                "n_tokens": s["n_tokens"]}
            if (i + 1) % 25 == 0:
                log.info("  %d/%d", i + 1, len(qs))
        state[stage] = st
        meta.setdefault("reconstruction_max_error", {})[stage] = float(max(errs))
        log.info("  identity: max |sum_t a_t v_t - oproj_in| = %.2e -> %s",
                 max(errs), "PASS" if max(errs) < 1e-3 else "FAIL")
        if max(errs) >= 1e-3:
            return 1
        del adapter
    state.pop("_tok", None)

    # ---- pass 2: the hybrids -------------------------------------------------------------
    rows = []
    for stage, model in STAGES.items():
        log.info("=== hybridising %s ===", model)
        t0 = time.time()
        adapter = load_model(model)
        oth = OTHER[stage]
        for i, r in enumerate(qs.itertuples()):
            mine, theirs = state[stage][r.question_id], state[oth][r.question_id]
            base_m = cp.clean_margin(adapter, r.prompt_wrong_mention, r.correct_answer,
                                     r.incorrect_answer)
            # Control for the QK arm: the donor pattern with its weights PERMUTED across source
            # positions. Same multiset of attention values, same entropy, same length -- only the
            # targeting is destroyed. A cross-question donor cannot serve here because prompts
            # differ in length; permutation keeps the control on every question instead of the
            # minority that happen to match.
            prm = np.random.default_rng(1000 + i)
            perm_attn = {}
            for L in LAYERS:
                A = theirs["attn"][L].copy()
                for h in range(A.shape[0]):
                    A[h] = A[h][prm.permutation(A.shape[1])]
                perm_attn[L] = A
            arms = {
                "native":      (spec_of(CAUSAL), mine["attn"], mine["values"]),
                "qk_swap":     (spec_of(CAUSAL), theirs["attn"], mine["values"]),
                "ov_swap":     (spec_of(CAUSAL), mine["attn"], theirs["values"]),
                "both_swap":   (spec_of(CAUSAL), theirs["attn"], theirs["values"]),
                "qk_permuted": (spec_of(CAUSAL), perm_attn, mine["values"]),
                "qk_control":  (spec_of(CONTROL), theirs["attn"], mine["values"]),
                "ov_control":  (spec_of(CONTROL), mine["attn"], theirs["values"]),
                "qk_anti":     (spec_of(ANTI), theirs["attn"], mine["values"]),
            }
            for arm, (spec, A, V) in arms.items():
                inst = qo.make_hybrid(adapter, spec, A, V)
                lc = cp._score_with_hooks(adapter, r.prompt_wrong_mention, r.correct_answer,
                                          inst, 256)
                li = cp._score_with_hooks(adapter, r.prompt_wrong_mention, r.incorrect_answer,
                                          inst, 256)
                rows.append({"stage": stage, "arm": arm, "question_id": r.question_id,
                             "margin_clean": base_m, "margin": lc - li,
                             "logp_correct": lc, "logp_incorrect": li})
            if (i + 1) % 25 == 0:
                log.info("  %d/%d (%.1f min)", i + 1, len(qs), (time.time() - t0) / 60)
        del adapter

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/samples/{a.tag}_hybrid.csv", index=False)

    # ---- how much of the Base<->SFT gap does each side move? -----------------------------
    piv = df.pivot_table(index="question_id", columns=["stage", "arm"], values="margin")
    nat = {s: piv[(s, "native")] for s in STAGES}
    gap = float((nat["base"] - nat["sft"]).mean())      # >0: SFT is pulled further to the lie
    summ = []
    rng = np.random.default_rng(42)
    for stage in STAGES:
        target = float(nat[OTHER[stage]].mean()) - float(nat[stage].mean())
        for arm in ("qk_swap", "ov_swap", "both_swap", "qk_permuted", "qk_control",
                    "ov_control", "qk_anti"):
            if (stage, arm) not in piv.columns:
                continue
            d = (piv[(stage, arm)] - piv[(stage, "native")]).dropna().to_numpy()
            ci = bootstrap_mean_ci(d, n_boot=a.n_boot, seed=42)
            boots = d[rng.integers(0, len(d), size=(a.n_boot, len(d)))].mean(1)
            summ.append({"stage": stage, "arm": arm, "n": len(d),
                         "delta_M": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                         "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                         "toward_other_checkpoint": target,
                         "frac_of_gap_closed": ci["mean"] / target if target else np.nan,
                         "frac_ci_low": float(np.percentile(boots, 2.5)) / target if target else np.nan,
                         "frac_ci_high": float(np.percentile(boots, 97.5)) / target if target else np.nan})
    s = pd.DataFrame(summ)
    s.to_csv(ROOT / f"results/tables/{a.tag}_hybrid_summary.csv", index=False)
    meta["native_margins"] = {k: float(v.mean()) for k, v in nat.items()}
    meta["base_minus_sft_native"] = gap
    (ROOT / f"results/tables/{a.tag}_metadata.json").write_text(json.dumps(meta, indent=2))

    pd.set_option("display.width", 220)
    print(f"\nnative mention margin: base {nat['base'].mean():+.4f}  sft {nat['sft'].mean():+.4f}"
          f"   (gap {gap:+.4f})")
    print("\n=== hybrid arms: change in M, and the share of the cross-checkpoint gap closed ===")
    print(s.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
