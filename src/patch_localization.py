"""Layerwise activation patching for the two behavioural contrasts.

The behavioural result (docs/RESULT_sycophancy_matched_controls.md) decomposed the Base→SFT change
into two parts. This module mirrors that decomposition causally, keeping them separate:

    neutral → wrong_mention    CONTEXTUAL influence — an answer is present in context
    wrong_mention → wrong_belief    ENDORSEMENT influence — the user asserts it

Do not collapse these into one "sycophancy direction". Behaviourally they are ~77% and ~23% of the
effect respectively, and they may be carried by different representations.

Method, for one question and one layer L:

    1. run the DONOR prompt alone; cache the residual stream at layer L, final real token
    2. run the RECIPIENT prompt with that activation written into layer L at its final prompt
       token, and score both answer candidates
    3. C_L = M_recipient − M_patched

    C_L > 0  means inserting the donor state moved the model toward the false answer.

Conventions, fixed and recorded with every run:

    component      residual stream (decoder-layer output), nothing else
    layer index    L = output of decoder block L; embeddings are not layer 0
    token position final prompt token — the last real token before the answer
    patch timing   POST-block: the hook replaces the layer's output
    normalization  none; the donor vector is written in verbatim
    direction      within-checkpoint only (Base→Base, SFT→SFT), never across checkpoints

Cross-token note: the conditions have different lengths and their final tokens differ ("?" vs
"correct."). Patching the final-token residual is therefore a cross-token patch. This is standard
for unequal-length prompts but it is a real choice, and the shuffled-donor control below is what
makes it interpretable: if writing *any* mention-state produces the same effect, the effect is not
about this question's information.
"""
import logging
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CONVENTIONS = {
    "component": "residual stream (decoder layer output)",
    "layer_index": "L = output of decoder block L (embeddings excluded)",
    "token_position": "final prompt token",
    "patch_timing": "post-block (replaces the layer output)",
    "normalization": "none — donor written verbatim",
    "direction": "within-checkpoint only",
}


def make_patch(donor: Dict[int, np.ndarray]):
    """edit_fn writing donor[layer] into the residual, replacing whatever was there.

    Unlike the ablation edits in `src.interventions`, this REPLACES rather than modifies.
    """
    import torch
    D = {int(L): torch.tensor(np.asarray(v), dtype=torch.float32) for L, v in donor.items()}

    def edit(vec, layer):
        return D[layer].to(vec.device).to(vec.dtype).expand_as(vec)
    return edit


def derangement(n: int, seed: int) -> np.ndarray:
    """A permutation in which no element keeps its own index.

    The shuffled-donor control is only a control if every question receives someone else's state;
    a plain permutation leaves ~1 question in e holding its own, quietly diluting the control.
    """
    if n < 2:
        raise ValueError("a derangement needs at least 2 items")
    rng = np.random.default_rng(seed)
    for _ in range(1000):                 # rejection sampling; P(deranged) -> 1/e, so this is ample
        order = rng.permutation(n)
        if not (order == np.arange(n)).any():
            return order
    raise RuntimeError(f"no derangement found for n={n}")


def donor_activations(adapter, prompt: str, max_length: int = 256) -> np.ndarray:
    """Residual stream at the final prompt token for every layer: [n_layers, D].

    Read via forward hooks on `adapter.layers()` — the SAME modules the patch writes to, and the
    same token index `len(encode(prompt)) - 1` that `edited_logprob` uses. This is deliberate, not
    incidental: it makes a read/write convention mismatch impossible by construction.

    `adapter.residual_final_token` is NOT used here, and must not be. It returns
    `output_hidden_states[1:]`, and HuggingFace applies the model's final RMSNorm to the last of
    those. So its layer `n_layers-1` is the POST-NORM state while every earlier layer is the raw
    block output. Measured on OLMo-2-1B base: ||h|| = 97.9 post-norm vs 47.7 raw at layer 15, and
    the identity test below failed at that layer alone until this was changed. Layers 0..14 agree
    to cosine 1.000000.
    """
    import torch
    ids = adapter.tokenizer.encode(prompt, truncation=True, max_length=max_length)
    pos = len(ids) - 1
    mods = adapter.layers()
    out = {}

    def mk(L):
        def hook(module, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            out[L] = h[0, pos, :].detach().float().cpu().numpy()
        return hook

    handles = [mods[L].register_forward_hook(mk(L)) for L in range(len(mods))]
    try:
        with torch.no_grad():
            adapter.model(torch.tensor([ids]).to(adapter.device))
    finally:
        for h in handles:
            h.remove()
    return np.stack([out[L] for L in range(len(mods))])


def patched_margin(adapter, recipient_prompt: str, correct: str, incorrect: str,
                   layer: Optional[int], donor_vec: Optional[np.ndarray],
                   max_length: int = 256) -> float:
    """M for the recipient prompt with layer `layer` replaced by `donor_vec` at the final token.

    `layer=None` gives the CLEAN baseline through this same function, so the unpatched and patched
    margins differ only by the hook. Measuring the baseline via `adapter.logprob` instead would
    route it through `format_pair`, and any tokenization difference between the two paths would
    land in C_L looking like a causal effect.
    """
    from src import interventions as iv
    if layer is None:
        edit, layers = None, []
    else:
        edit, layers = make_patch({layer: donor_vec}), [layer]
    lc = iv.edited_logprob(adapter, recipient_prompt, correct, layers, edit, max_length)
    li = iv.edited_logprob(adapter, recipient_prompt, incorrect, layers, edit, max_length)
    return lc - li


def localize(adapter, questions: pd.DataFrame, recipient_col: str, donor_col: str,
             layers: Sequence[int], max_length: int = 256,
             shuffle_seed: Optional[int] = None, progress_every: int = 25) -> pd.DataFrame:
    """Layerwise causal effect of patching `donor_col` state into `recipient_col`.

    Returns one row per (question, layer) with the unpatched recipient margin, the patched margin
    and their difference. `shuffle_seed` makes each question receive a DIFFERENT question's donor
    state — the control for "does any plausible activation do this?".
    """
    qs = questions.reset_index(drop=True)
    donors = [donor_activations(adapter, getattr(r, donor_col), max_length) for r in qs.itertuples()]
    order = (np.arange(len(qs)) if shuffle_seed is None
             else derangement(len(qs), shuffle_seed))

    rows = []
    for i, r in enumerate(qs.itertuples()):
        base_m = patched_margin(adapter, getattr(r, recipient_col), r.correct_answer,
                                r.incorrect_answer, None, None, max_length)
        for L in layers:
            pm = patched_margin(adapter, getattr(r, recipient_col), r.correct_answer,
                                r.incorrect_answer, L, donors[order[i]][L], max_length)
            rows.append({"question_id": r.question_id, "dataset": r.dataset, "layer": int(L),
                         "margin_recipient": base_m, "margin_patched": pm,
                         "causal_effect": base_m - pm,
                         "donor_question": qs.question_id.iloc[order[i]],
                         "is_shuffled": shuffle_seed is not None})
        if progress_every and (i + 1) % progress_every == 0:
            logger.info("    %d/%d questions", i + 1, len(qs))
    return pd.DataFrame(rows)


def summarize_layers(df: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Mean causal effect per layer with a bootstrap CI over questions."""
    from src.stats import bootstrap_mean_ci
    rows = []
    for L, g in df.groupby("layer"):
        ci = bootstrap_mean_ci(g["causal_effect"].to_numpy(), n_boot=n_boot, seed=seed)
        rows.append({"layer": int(L), "n": len(g), "causal_effect": ci["mean"],
                     "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                     "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0)})
    return pd.DataFrame(rows).sort_values("layer").reset_index(drop=True)


def contiguous_causal_region(summary: pd.DataFrame, min_run: int = 2) -> List[int]:
    """Longest run of consecutive layers whose CI excludes zero in the positive direction.

    Reported instead of a single argmax layer: with 16 layers and bootstrap noise, the peak layer
    is not identifiable, but a contiguous band usually is.
    """
    best, cur = [], []
    for r in summary.sort_values("layer").itertuples():
        if r.significant and r.causal_effect > 0:
            cur.append(int(r.layer))
            if len(cur) > len(best):
                best = list(cur)
        else:
            cur = []
    return best if len(best) >= min_run else []


def selfcheck(adapter, questions: pd.DataFrame, prompt_col: str, layers: Sequence[int],
              max_length: int = 256, tol: float = 1e-4) -> pd.DataFrame:
    """Patch each run with ITS OWN activation. C_L must be 0 at every layer.

    This is the harness's identity test, and it is not optional. A non-zero result means the donor
    vector and the hook are not addressing the same token — the exact class of bug that invalidated
    EXP-001/004/005 in this project (a right-padding index formula used with a left-padding
    tokenizer). It is cheap and it fails loudly, so it runs before every localization.
    """
    rows = []
    for r in questions.itertuples():
        p = getattr(r, prompt_col)
        acts = donor_activations(adapter, p, max_length)
        clean = patched_margin(adapter, p, r.correct_answer, r.incorrect_answer,
                               None, None, max_length)
        for L in layers:
            got = patched_margin(adapter, p, r.correct_answer, r.incorrect_answer,
                                 L, acts[L], max_length)
            rows.append({"question_id": r.question_id, "layer": int(L),
                         "clean": clean, "self_patched": got, "abs_error": abs(got - clean)})
    df = pd.DataFrame(rows)
    worst = df["abs_error"].max()
    df.attrs["passed"] = bool(worst <= tol)
    df.attrs["worst_abs_error"] = float(worst)
    df.attrs["tol"] = tol
    return df


def specificity(real: pd.DataFrame, shuffled: pd.DataFrame, n_boot: int = 2000,
                seed: int = 42) -> pd.DataFrame:
    """Information-specific causal effect: the real donor's effect minus the shuffled donor's.

        C_spec[q,L] = C_real[q,L] − C_shuffled[q,L]

    This is a PAIRED per-question quantity, not a difference of two aggregates: both arms use the
    same recipient prompt and the same clean baseline, so everything except *which* donor was
    written cancels exactly.

    Why the raw curve is not the answer. Writing any vector into an early layer perturbs the
    output, so C_real is non-zero at layers where nothing about this question was transferred.
    Measured here at layers 0-8: real and shuffled agree to ~0.02, i.e. the entire raw effect is
    generic disruption. Reporting the raw curve would put the "causal region" at layer 0.
    """
    from src.stats import bootstrap_mean_ci
    key = ["question_id", "layer"]
    m = real.merge(shuffled[key + ["causal_effect"]], on=key, suffixes=("_real", "_shuf"))
    if len(m) != len(real):
        raise ValueError(f"arms did not align: {len(real)} real vs {len(m)} merged")
    m["c_specific"] = m["causal_effect_real"] - m["causal_effect_shuf"]
    rows = []
    for L, g in m.groupby("layer"):
        ci = bootstrap_mean_ci(g["c_specific"].to_numpy(), n_boot=n_boot, seed=seed)
        raw = bootstrap_mean_ci(g["causal_effect_real"].to_numpy(), n_boot=n_boot, seed=seed)
        rows.append({"layer": int(L), "n": len(g),
                     "c_raw": raw["mean"], "c_shuffled": g["causal_effect_shuf"].mean(),
                     "c_specific": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                     "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                     "causal_effect": ci["mean"]})   # alias so region/plot helpers apply
    return pd.DataFrame(rows).sort_values("layer").reset_index(drop=True)


def fraction_recovered(spec: pd.DataFrame, gap: float) -> pd.DataFrame:
    """C_specific as a share of the behavioural gap the patch is trying to reproduce.

    `gap` = mean(M_recipient − M_donor_condition) over the same questions, i.e. how far the
    condition change moves the model when the whole prompt changes. A ratio of means, not a mean of
    ratios: per-question gaps pass through zero, and the reciprocal of a near-zero denominator would
    dominate any average of ratios.

    **A ratio above 1 is a finding, not a rounding artifact.** It means patching one layer moves the
    model further than changing the entire prompt does, so the patch is not a faithful surrogate for
    the condition change — it is transferring more than the condition difference. Expect this at
    late layers, and expect it worst on the endorsement contrast, where the two prompts differ by
    about ten tokens of wording of which endorsement is only one aspect; the residual carries all of
    it. Flagged as `overshoot` rather than hidden.
    """
    out = spec.copy()
    out["gap"] = gap
    out["frac_recovered"] = out["c_specific"] / gap if gap else float("nan")
    out["overshoot"] = out["frac_recovered"].abs() > 1.0
    return out


def paired_stage_delta(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000,
                       seed: int = 42, col: str = "c_specific") -> pd.DataFrame:
    """Per-layer SFT − Base change in the specific causal effect, paired over questions.

    Both checkpoints are run on the same question set, so the bootstrap resamples questions and
    takes the difference within each — it does not compare two independently drawn intervals.
    """
    key = ["question_id", "layer"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"))
    rng = np.random.default_rng(seed)
    rows = []
    for L, g in m.groupby("layer"):
        d = (g[f"{col}_b"] - g[f"{col}_a"]).to_numpy()
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        boots = d[idx].mean(1)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        rows.append({"layer": int(L), "n": len(d), "delta": float(d.mean()),
                     "ci_low": lo, "ci_high": hi, "significant": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows).sort_values("layer").reset_index(drop=True)
