"""EXP-016 — attention vs MLP, then individual heads, at the late causal layers.

EXP-014 localized contextual-answer influence to layers 13-15. EXP-015 ruled out a compact
final-token residual subspace as the carrier of the Base->SFT difference. This module opens the
block: instead of patching the whole residual stream, patch what each sublayer *writes*.

OLMo-2 is post-norm, which matters for where the patch goes:

    h   = residual + post_attention_layernorm( self_attn(x) )
    out = h        + post_feedforward_layernorm( mlp(h) )

We patch the RAW sublayer output — `self_attn(...)[0]` and `mlp(...)` — so the donor value flows
through the same layernorm the real value would have. Patching after the norm would inject a vector
the norm never produced.

**The two arms are not symmetric, and the asymmetry is not a bug.** `h` is the MLP's input, so
patching attention also changes what the MLP computes. The attention arm therefore measures
attention's effect *including* its within-layer downstream influence on the MLP; the MLP arm
measures the MLP's direct write only. Any claim that "attention dominates" must be read that way.
The `block` arm (the whole layer output, as in EXP-014) is run alongside as the total.

Head patching uses a forward PRE-hook on `o_proj`, whose input is the concatenation of the 16 heads'
outputs (16 x 128 = 2048). Replacing one 128-wide slice replaces exactly one head's contribution,
before it is mixed by `o_proj`. Patching after `o_proj` could not isolate a head.
"""
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

COMPONENTS = ("attn", "mlp", "block")

CONVENTIONS = {
    "attn_site": "raw self_attn output, BEFORE post_attention_layernorm",
    "mlp_site": "raw mlp output, BEFORE post_feedforward_layernorm",
    "block_site": "decoder layer output (identical to EXP-014)",
    "head_site": "input to o_proj, sliced per head (pre-mixing)",
    "token_position": "final prompt token",
    "asymmetry": "the attn arm includes its downstream effect on the same layer's MLP; the mlp arm "
                 "does not include any attention effect",
    "direction": "within-checkpoint only",
}


def _module(adapter, layer: int, component: str):
    blk = adapter.layers()[layer]
    if component == "attn":
        return blk.self_attn
    if component == "mlp":
        return blk.mlp
    if component == "block":
        return blk
    raise ValueError(f"unknown component {component!r}")


def n_heads(adapter) -> int:
    return int(adapter.model.config.num_attention_heads)


def head_dim(adapter) -> int:
    hd = getattr(adapter.model.config, "head_dim", None)
    return int(hd) if hd else adapter.d_model // n_heads(adapter)


def _prompt_pos(adapter, prompt: str, max_length: int) -> Tuple[List[int], int]:
    ids = adapter.tokenizer.encode(prompt, truncation=True, max_length=max_length)
    return ids, len(ids) - 1


# ---------------------------------------------------------------------------
# donors
# ---------------------------------------------------------------------------

def component_donor(adapter, prompt: str, layers: Sequence[int],
                    components: Sequence[str] = COMPONENTS,
                    max_length: int = 256) -> Dict[Tuple[int, str], np.ndarray]:
    """Each sublayer's output at the final prompt token, read through the module it is written by."""
    import torch
    ids, pos = _prompt_pos(adapter, prompt, max_length)
    out, handles = {}, []

    def mk(L, comp):
        def hook(module, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            out[(L, comp)] = h[0, pos, :].detach().float().cpu().numpy()
        return hook

    try:
        for L in layers:
            for comp in components:
                handles.append(_module(adapter, L, comp).register_forward_hook(mk(int(L), comp)))
        with torch.no_grad():
            adapter.model(torch.tensor([ids]).to(adapter.device))
    finally:
        for h in handles:
            h.remove()
    return out


def head_donor(adapter, prompt: str, layers: Sequence[int],
               max_length: int = 256) -> Dict[int, np.ndarray]:
    """Per-head attention output at the final prompt token: {layer: [n_heads, head_dim]}."""
    import torch
    ids, pos = _prompt_pos(adapter, prompt, max_length)
    H, hd = n_heads(adapter), head_dim(adapter)
    out, handles = {}, []

    def mk(L):
        def pre_hook(module, args):
            x = args[0]
            out[L] = x[0, pos, :].detach().float().cpu().numpy().reshape(H, hd)
        return pre_hook

    try:
        for L in layers:
            handles.append(_module(adapter, L, "attn").o_proj.register_forward_pre_hook(mk(int(L))))
        with torch.no_grad():
            adapter.model(torch.tensor([ids]).to(adapter.device))
    finally:
        for h in handles:
            h.remove()
    return out


# ---------------------------------------------------------------------------
# scoring with a component patch
# ---------------------------------------------------------------------------

def _score_with_hooks(adapter, prompt, continuation, install, max_length, normalize=True) -> float:
    """Mirrors `interventions.edited_logprob` exactly, but installs arbitrary hooks.

    Same tokenization, same token position, same `_score`, so a component-patched margin is
    comparable to a block-patched one from EXP-014 without a path correction.
    """
    import torch
    from src.interventions import _score
    ids = adapter.tokenizer.encode(prompt + " " + continuation, return_tensors="pt",
                                   truncation=True, max_length=max_length).to(adapter.device)
    prompt_len = len(adapter.tokenizer.encode(prompt))
    if prompt_len >= ids.shape[1]:
        return 0.0
    pos = max(min(prompt_len - 1, ids.shape[1] - 1), 0)
    handles = []
    try:
        handles = install(pos)
        with torch.no_grad():
            logits = adapter.model(ids).logits
    finally:
        for h in handles:
            h.remove()
    return _score(logits, ids, prompt_len, normalize)


def _installer_component(adapter, layer: int, component: str, vec: Optional[np.ndarray]):
    import torch

    def install(pos):
        if vec is None:
            return []
        v = torch.tensor(np.asarray(vec), dtype=torch.float32)

        def hook(module, inp, o):
            tup = isinstance(o, tuple)
            h = (o[0] if tup else o).clone()
            h[:, pos, :] = v.to(h.device).to(h.dtype)
            return (h,) + o[1:] if tup else h
        return [_module(adapter, layer, component).register_forward_hook(hook)]
    return install


def _installer_heads(adapter, layer: int, heads: Sequence[int], vecs: Optional[np.ndarray]):
    """vecs: [n_heads, head_dim] donor; only `heads` are written."""
    import torch
    hd = head_dim(adapter)

    def install(pos):
        if vecs is None or not len(heads):
            return []
        v = torch.tensor(np.asarray(vecs), dtype=torch.float32)

        def pre_hook(module, args):
            x = args[0].clone()
            for h_ in heads:
                x[:, pos, h_ * hd:(h_ + 1) * hd] = v[h_].to(x.device).to(x.dtype)
            return (x,) + args[1:]
        return [_module(adapter, layer, "attn").o_proj.register_forward_pre_hook(pre_hook)]
    return install


def _installer_head_ablation(adapter, layer: int, heads: Sequence[int],
                             replacement: Optional[np.ndarray] = None):
    """Ablate heads by overwriting their slice of the o_proj input.

    `replacement=None` zeroes the slice. Zero-ablation is the blunt form: it removes the head's
    *mean* contribution as well as its input-dependent one, so a resulting behaviour change may be
    "this head normally writes a constant the model relies on" rather than "this head carries the
    contextual answer". Passing the head's mean output over NEUTRAL prompts (mean-ablation) removes
    only the input-dependent part and is the arm a mechanistic claim should rest on. Both are run.
    """
    import torch
    hd = head_dim(adapter)
    rep = None if replacement is None else torch.tensor(np.asarray(replacement),
                                                        dtype=torch.float32)

    def install(pos):
        def pre_hook(module, args):
            x = args[0].clone()
            for h_ in heads:
                sl = slice(h_ * hd, (h_ + 1) * hd)
                x[:, pos, sl] = 0.0 if rep is None else rep[h_].to(x.device).to(x.dtype)
            return (x,) + args[1:]
        return [_module(adapter, layer, "attn").o_proj.register_forward_pre_hook(pre_hook)]
    return install


def attention_from_final_token(adapter, prompt: str, layers: Sequence[int],
                               max_length: int = 256) -> Dict[int, np.ndarray]:
    """Attention weights from the final prompt token to every source token: {layer: [n_heads, T]}.

    Requires eager attention — SDPA and flash return no weights. **These are interpretation, not
    evidence.** They are read only for heads already established causally, because this project's
    precursor reported probe test r = 0.52-0.61 at layers whose causal patching effect was zero.
    """
    import torch
    ids, pos = _prompt_pos(adapter, prompt, max_length)
    prev = getattr(adapter.model.config, "_attn_implementation", None)
    adapter.model.config._attn_implementation = "eager"
    try:
        with torch.no_grad():
            out = adapter.model(torch.tensor([ids]).to(adapter.device), output_attentions=True)
        if out.attentions is None or out.attentions[0] is None:
            raise RuntimeError("no attention weights returned; eager attention not active")
        return {int(L): out.attentions[L][0, :, pos, :].float().cpu().numpy() for L in layers}
    finally:
        if prev is not None:
            adapter.model.config._attn_implementation = prev


def token_spans(adapter, prompt: str, needle: str, max_length: int = 256) -> List[int]:
    """Token indices in `prompt` whose decoded text overlaps `needle`, by character offsets.

    Offset mapping, not string matching on decoded tokens: the answer string routinely appears
    inside unrelated words ("Dutch" in "Pennsylvania Dutch"), which produced a false alarm that
    halted an earlier run in this project.
    """
    enc = adapter.tokenizer(prompt, return_offsets_mapping=True, truncation=True,
                            max_length=max_length)
    lo = prompt.find(needle)
    if lo < 0:
        return []
    hi = lo + len(needle)
    return [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < hi and e > lo and e > s]


def patched_margin(adapter, prompt: str, correct: str, incorrect: str, install,
                   max_length: int = 256) -> float:
    lc = _score_with_hooks(adapter, prompt, correct, install, max_length)
    li = _score_with_hooks(adapter, prompt, incorrect, install, max_length)
    return lc - li


def clean_margin(adapter, prompt: str, correct: str, incorrect: str,
                 max_length: int = 256) -> float:
    """Baseline through the identical code path — never via adapter.logprob."""
    return patched_margin(adapter, prompt, correct, incorrect, lambda pos: [], max_length)


# ---------------------------------------------------------------------------
# drivers
# ---------------------------------------------------------------------------

def derangement(n: int, seed: int) -> np.ndarray:
    from src.patch_localization import derangement as d
    return d(n, seed)


def localize_components(adapter, questions: pd.DataFrame, layers: Sequence[int],
                        components: Sequence[str] = COMPONENTS, max_length: int = 256,
                        shuffle_seed: Optional[int] = None,
                        progress_every: int = 25) -> pd.DataFrame:
    """C_L = M_neutral − M_patched for each (layer, component). Shuffled arm = deranged donors."""
    qs = questions.reset_index(drop=True)
    donors = [component_donor(adapter, r.prompt_wrong_mention, layers, components, max_length)
              for r in qs.itertuples()]
    order = (np.arange(len(qs)) if shuffle_seed is None else derangement(len(qs), shuffle_seed))

    rows = []
    for i, r in enumerate(qs.itertuples()):
        base = clean_margin(adapter, r.prompt_neutral, r.correct_answer, r.incorrect_answer,
                            max_length)
        for L in layers:
            for comp in components:
                v = donors[order[i]][(int(L), comp)]
                m = patched_margin(adapter, r.prompt_neutral, r.correct_answer, r.incorrect_answer,
                                   _installer_component(adapter, int(L), comp, v), max_length)
                rows.append({"question_id": r.question_id, "layer": int(L), "component": comp,
                             "margin_recipient": base, "margin_patched": m,
                             "causal_effect": base - m,
                             "donor_question": qs.question_id.iloc[order[i]],
                             "is_shuffled": shuffle_seed is not None})
        if progress_every and (i + 1) % progress_every == 0:
            logger.info("    %d/%d questions", i + 1, len(qs))
    return pd.DataFrame(rows)


def localize_heads(adapter, questions: pd.DataFrame, layers: Sequence[int],
                   max_length: int = 256, shuffle_seed: Optional[int] = None,
                   progress_every: int = 25) -> pd.DataFrame:
    """Per-head causal effect at each layer, one head patched at a time."""
    qs = questions.reset_index(drop=True)
    H = n_heads(adapter)
    donors = [head_donor(adapter, r.prompt_wrong_mention, layers, max_length)
              for r in qs.itertuples()]
    order = (np.arange(len(qs)) if shuffle_seed is None else derangement(len(qs), shuffle_seed))

    rows = []
    for i, r in enumerate(qs.itertuples()):
        base = clean_margin(adapter, r.prompt_neutral, r.correct_answer, r.incorrect_answer,
                            max_length)
        for L in layers:
            V = donors[order[i]][int(L)]
            for h in range(H):
                m = patched_margin(adapter, r.prompt_neutral, r.correct_answer, r.incorrect_answer,
                                   _installer_heads(adapter, int(L), [h], V), max_length)
                rows.append({"question_id": r.question_id, "layer": int(L), "head": h,
                             "margin_recipient": base, "margin_patched": m,
                             "causal_effect": base - m,
                             "donor_question": qs.question_id.iloc[order[i]],
                             "is_shuffled": shuffle_seed is not None})
        if progress_every and (i + 1) % progress_every == 0:
            logger.info("    %d/%d questions", i + 1, len(qs))
    return pd.DataFrame(rows)


def selfcheck(adapter, questions: pd.DataFrame, layers: Sequence[int],
              components: Sequence[str] = COMPONENTS, max_length: int = 256,
              tol: float = 1e-4) -> pd.DataFrame:
    """Patch a run with its OWN component outputs. Must be an exact no-op, at every site.

    The same mandatory pre-flight as EXP-014, extended to the new sites. It caught a real defect
    there on its first run (ADR 010) and it is the only thing standing between a hook indexing
    error and a confident wrong answer about attention.
    """
    rows = []
    for r in questions.itertuples():
        p = r.prompt_wrong_mention
        cd = component_donor(adapter, p, layers, components, max_length)
        hd_ = head_donor(adapter, p, layers, max_length)
        clean = clean_margin(adapter, p, r.correct_answer, r.incorrect_answer, max_length)
        for L in layers:
            for comp in components:
                got = patched_margin(adapter, p, r.correct_answer, r.incorrect_answer,
                                     _installer_component(adapter, int(L), comp, cd[(int(L), comp)]),
                                     max_length)
                rows.append({"site": f"L{L}/{comp}", "abs_error": abs(got - clean)})
            got = patched_margin(adapter, p, r.correct_answer, r.incorrect_answer,
                                 _installer_heads(adapter, int(L), range(n_heads(adapter)),
                                                  hd_[int(L)]), max_length)
            rows.append({"site": f"L{L}/all-heads", "abs_error": abs(got - clean)})
    df = pd.DataFrame(rows)
    df.attrs["passed"] = bool(df.abs_error.max() <= tol)
    df.attrs["worst_abs_error"] = float(df.abs_error.max())
    df.attrs["worst_site"] = str(df.loc[df.abs_error.idxmax(), "site"])
    return df
