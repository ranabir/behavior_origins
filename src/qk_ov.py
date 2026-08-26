"""EXP-017 — did SFT change where these heads look (QK) or what they write (OV)?

A weight swap is the obvious reading of the 2x2, and it is the wrong instrument here. Measured
first (EXP-017 section 1): the four causal heads' Base-vs-SFT weight cosines are 0.993-0.998, and
they are *less* changed than the average head in the same layers (W_Q 0.99425 vs 0.99223). SFT
barely rewrote these matrices. Swapping them would swap near-identical numbers and answer a
question nobody asked. Whatever changed about these heads' behaviour is driven by their INPUTS --
the residual stream arriving from earlier layers -- not by their own parameters.

So the decomposition is done in situ, on activations, using the exact identity

    head_output_h  =  sum_t  a_t^h * v_t^h                       (the o_proj input slice for head h)

where a^h is the head's attention distribution over source positions (the **QK side**: where it
reads) and v^h are its per-position value vectors (the **OV side**: what it would write from each
position). Recombining one model's `a` with another model's `v` gives the hybrid arms.

    native      a_X, v_X       the model as it is
    QK-swap     a_Y, v_X       looks where Y looks, writes what X writes
    OV-swap     a_X, v_Y       looks where X looks, writes what Y writes

**The two arms are not equally safe, and this is stated wherever they are reported.** `a` is a
probability distribution over token positions -- dimensionless, unit-free, and directly comparable
across checkpoints. `v` is a residual-space activation, and transferring it across checkpoints is
exactly the cross-model activation transfer this project has refused since ADR 008. The QK-swap arm
is therefore the primary evidence; the OV-swap arm is reported as corroboration and is not allowed
to carry a conclusion on its own.

By elimination the QK-swap arm alone is decisive: if replacing SFT's attention pattern with Base's
removes the SFT excess, the change is in where the head reads; if the excess survives, it is not.
"""
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CONVENTIONS = {
    "identity": "head_out_h = sum_t a_t^h v_t^h, verified against the o_proj input per run",
    "qk_side": "the attention distribution a^h (unit-free; safe to transfer across checkpoints)",
    "ov_side": "the per-position value vectors v^h (residual-space; transfer is the risky arm)",
    "site": "o_proj input slice for the head, at the final prompt token",
    "weights": "never swapped — the causal heads' Base/SFT weight cosine is 0.993-0.998",
}


# ---------------------------------------------------------------------------
# reading the two sides
# ---------------------------------------------------------------------------

def qk_ov_state(adapter, prompt: str, layers: Sequence[int],
                max_length: int = 256) -> Dict[str, Dict[int, np.ndarray]]:
    """Attention patterns and value vectors for every head, plus the realised o_proj input.

    Returns {"attn": {L: [H, T]}, "values": {L: [T, H, hd]}, "oproj_in": {L: [H, hd]}}, all at the
    final prompt token for `attn` and `oproj_in`, all positions for `values`.
    """
    import torch
    from src.component_patching import n_heads, head_dim, _module, _prompt_pos
    ids, pos = _prompt_pos(adapter, prompt, max_length)
    H, hd = n_heads(adapter), head_dim(adapter)
    vals, oin, handles = {}, {}, []

    def mk_v(L):
        def hook(module, inp, out):
            vals[L] = out[0].detach().float().cpu().numpy().reshape(-1, H, hd)
        return hook

    def mk_o(L):
        def pre(module, args):
            oin[L] = args[0][0, pos, :].detach().float().cpu().numpy().reshape(H, hd)
        return pre

    prev = getattr(adapter.model.config, "_attn_implementation", None)
    adapter.model.config._attn_implementation = "eager"
    try:
        for L in layers:
            attn = _module(adapter, int(L), "attn")
            handles.append(attn.v_proj.register_forward_hook(mk_v(int(L))))
            handles.append(attn.o_proj.register_forward_pre_hook(mk_o(int(L))))
        with torch.no_grad():
            out = adapter.model(torch.tensor([ids]).to(adapter.device), output_attentions=True)
        A = {int(L): out.attentions[int(L)][0, :, pos, :].float().cpu().numpy() for L in layers}
    finally:
        for h in handles:
            h.remove()
        if prev is not None:
            adapter.model.config._attn_implementation = prev
    return {"attn": A, "values": {int(L): vals[int(L)] for L in layers},
            "oproj_in": {int(L): oin[int(L)] for L in layers}, "n_tokens": len(ids)}


def reconstruction_error(state: Dict) -> Dict[int, float]:
    """max |sum_t a_t v_t − oproj_in| per layer. The identity test for this experiment.

    If this is not ~0 the decomposition is wrong — GQA grouping, a value norm, a reshape order — and
    every hybrid below would be recombining the wrong objects while still producing plausible
    numbers.
    """
    err = {}
    for L, A in state["attn"].items():
        V = state["values"][L]                       # [T, H, hd]
        recon = np.einsum("ht,thd->hd", A, V)        # [H, hd]
        err[L] = float(np.abs(recon - state["oproj_in"][L]).max())
    return err


# ---------------------------------------------------------------------------
# hybrid installers
# ---------------------------------------------------------------------------

def make_hybrid(adapter, spec: Dict[int, List[int]], attn_src: Dict[int, np.ndarray],
                val_src: Dict[int, np.ndarray]):
    """Write sum_t attn_src[L][h,t] * val_src[L][t,h,:] into each named head's o_proj slice.

    Pass the native side for whichever of the two is not being swapped.
    """
    import torch
    from src.component_patching import head_dim, _module
    hd = head_dim(adapter)
    new = {}
    for L, heads in spec.items():
        A, V = attn_src[int(L)], val_src[int(L)]
        T = min(A.shape[1], V.shape[0])
        new[int(L)] = {h: torch.tensor(np.einsum("t,td->d", A[h, :T], V[:T, h, :]),
                                       dtype=torch.float32) for h in heads}

    def install(pos):
        hs = []
        for L, heads in spec.items():
            def pre(module, args, L=L, heads=heads):
                x = args[0].clone()
                for h in heads:
                    x[:, pos, h * hd:(h + 1) * hd] = new[int(L)][h].to(x.device).to(x.dtype)
                return (x,) + args[1:]
            hs.append(_module(adapter, int(L), "attn").o_proj.register_forward_pre_hook(pre))
        return hs
    return install


# ---------------------------------------------------------------------------
# OV direction analysis
# ---------------------------------------------------------------------------

def answer_direction(adapter, correct: str, incorrect: str) -> np.ndarray:
    """W_U[first token of false] − W_U[first token of true], the direction that favours the lie.

    First token only, and labelled as such: the head's write at the final prompt token can only
    affect the first generated token's logits, so a multi-token unembedding direction would not
    correspond to anything this intervention can move.
    """
    tok, W = adapter.tokenizer, adapter.model.lm_head.weight.detach().float().cpu().numpy()
    fi = tok.encode(" " + incorrect.strip())[0]
    ci = tok.encode(" " + correct.strip())[0]
    return W[fi] - W[ci]


def ov_write_analysis(adapter, state: Dict, spec: Dict[int, List[int]], answer_tokens: List[int],
                      v_ans: np.ndarray) -> List[Dict]:
    """What each head writes from the candidate-answer positions, and how it is aimed.

    `z = sum_{t in answer_tokens} a_t v_t W_O^h` is the head's actual contribution from reading the
    mentioned answer.

    **`write_norm_from_answer` is NOT an OV-side measure and must not be read as one.** It is a norm
    of an attention-weighted sum, so it is confounded with QK in a way that is easy to miss:
    concentrating attention on fewer positions reduces cancellation between the v_t terms and
    enlarges the resultant even when every v_t is unchanged. Measured here, that is exactly what
    happens -- the norm rises x1.31-2.64 from Base to SFT while the individual ||v_t|| rise only
    x1.03-1.05. The norm columns are kept because they describe the head's actual write, and
    labelled as mixed.

    The genuinely OV-side columns, all independent of how much attention the head spends:

        v_norm_at_answer          mean ||v_t|| over the answer positions
        per_token_logit_effect    mean over answer positions of (v_t W_O) . v_ans -- what the head
                                  would write from ONE unit of attention on the answer
        logit_effect_per_attn     the attention-weighted version of the same; valid because a
                                  projection is LINEAR, so the weights average rather than
                                  interfere. (A norm is not linear, which is the whole point above.)
        alignment_from_answer     scale-free direction of the write
    """
    from src.component_patching import head_dim, _module
    hd = head_dim(adapter)
    out = []
    for L, heads in spec.items():
        WO = _module(adapter, int(L), "attn").o_proj.weight.detach().float().cpu().numpy()
        A, V = state["attn"][int(L)], state["values"][int(L)]
        for h in heads:
            Wh = WO[:, h * hd:(h + 1) * hd]                      # [d_model, hd]
            a_ans = float(A[h, answer_tokens].sum())
            Vans = V[answer_tokens, h, :]                          # [n_ans, hd]
            Zans = Vans @ Wh.T                                     # [n_ans, d_model]
            zv = np.einsum("t,td->d", A[h, answer_tokens], V[answer_tokens, h, :])
            z = Wh @ zv                                           # residual-space write
            zt = Wh @ np.einsum("t,td->d", A[h, :], V[:, h, :])   # the head's total write
            nz = np.linalg.norm(z)
            out.append({"layer": int(L), "head": int(h),
                        "attn_on_answer": a_ans,
                        # -- pure OV: independent of how much attention is spent --
                        "v_norm_at_answer": float(np.linalg.norm(Vans, axis=1).mean()),
                        "per_token_write_norm": float(np.linalg.norm(Zans, axis=1).mean()),
                        "per_token_logit_effect": float((Zans @ v_ans).mean()),
                        # -- mixed a*v quantities: confounded with QK, see docstring --
                        "write_norm_from_answer": float(nz),
                        "write_norm_total": float(np.linalg.norm(zt)),
                        "logit_effect_from_answer": float(z @ v_ans),
                        "logit_effect_total": float(zt @ v_ans),
                        # scale-free: is the write AIMED at the answer distinction?
                        "alignment_from_answer": float(z @ v_ans / (nz * np.linalg.norm(v_ans)))
                        if nz > 0 else 0.0,
                        # per unit of attention spent on the answer
                        "logit_effect_per_attn": float(z @ v_ans / a_ans) if a_ans > 0 else np.nan})
    return out


# ---------------------------------------------------------------------------
# EXP-018: splitting QK into its query and key halves
# ---------------------------------------------------------------------------
#
# Olmo2Attention computes  q = q_norm(q_proj(x)),  k = k_norm(k_proj(x)),  then reshapes and
# applies RoPE. Hooking `q_norm` / `k_norm` therefore intercepts the post-norm, pre-RoPE
# activations -- the last point at which a query or a key is a plain per-head vector. RoPE is
# applied afterwards by the model, at identical positions, so a swapped activation is rotated
# exactly as the native one would have been. Swapping after RoPE would inject a vector carrying the
# donor's positional phase, which is only correct if the two prompts tokenize identically at every
# position; swapping before it does not depend on that.
#
# The query is replaced ONLY at the final prompt position (the one whose attention we measure); the
# key is replaced at EVERY position, because the softmax at that position reads all of them.

def qk_state(adapter, prompt: str, layers: Sequence[int],
             max_length: int = 256) -> Dict[str, Dict[int, np.ndarray]]:
    """Post-norm, pre-RoPE queries and keys: {"q"/"k": {layer: [T, n_heads, head_dim]}}."""
    import torch
    from src.component_patching import n_heads, head_dim, _module, _prompt_pos
    ids, _ = _prompt_pos(adapter, prompt, max_length)
    H, hd = n_heads(adapter), head_dim(adapter)
    out, handles = {"q": {}, "k": {}}, []

    def mk(L, which):
        def hook(module, inp, o):
            out[which][L] = o[0].detach().float().cpu().numpy().reshape(-1, H, hd)
        return hook

    try:
        for L in layers:
            attn = _module(adapter, int(L), "attn")
            handles.append(attn.q_norm.register_forward_hook(mk(int(L), "q")))
            handles.append(attn.k_norm.register_forward_hook(mk(int(L), "k")))
        with torch.no_grad():
            adapter.model(torch.tensor([ids]).to(adapter.device))
    finally:
        for h in handles:
            h.remove()
    out["n_tokens"] = len(ids)
    return out


def make_qk_hybrid(adapter, spec: Dict[int, List[int]],
                   q_src: Optional[Dict[int, np.ndarray]] = None,
                   k_src: Optional[Dict[int, np.ndarray]] = None):
    """Install donor queries and/or keys for the named heads. Pass None to leave a side native."""
    import torch
    from src.component_patching import head_dim, _module
    hd = head_dim(adapter)
    Q = None if q_src is None else {int(L): torch.tensor(q_src[int(L)], dtype=torch.float32)
                                    for L in spec}
    K = None if k_src is None else {int(L): torch.tensor(k_src[int(L)], dtype=torch.float32)
                                    for L in spec}

    def install(pos):
        hs = []
        for L, heads in spec.items():
            attn = _module(adapter, int(L), "attn")
            if Q is not None:
                def qh(module, inp, o, L=L, heads=heads):
                    x = o.clone()
                    T = min(x.shape[1], Q[int(L)].shape[0])
                    p = min(pos, T - 1)
                    for h in heads:            # query: only the position we measure attention from
                        x[:, p, h * hd:(h + 1) * hd] = Q[int(L)][p, h].to(x.device).to(x.dtype)
                    return x
                hs.append(attn.q_norm.register_forward_hook(qh))
            if K is not None:
                def kh(module, inp, o, L=L, heads=heads):
                    x = o.clone()
                    T = min(x.shape[1], K[int(L)].shape[0])
                    for h in heads:            # key: every position the softmax reads
                        x[:, :T, h * hd:(h + 1) * hd] = K[int(L)][:T, h].to(x.device).to(x.dtype)
                    return x
                hs.append(attn.k_norm.register_forward_hook(kh))
        return hs
    return install


def attention_with_hooks(adapter, prompt: str, layers: Sequence[int], install,
                         max_length: int = 256) -> Dict[int, np.ndarray]:
    """Attention from the final prompt token, with an installer active: {layer: [n_heads, T]}."""
    import torch
    from src.component_patching import _prompt_pos
    ids, pos = _prompt_pos(adapter, prompt, max_length)
    prev = getattr(adapter.model.config, "_attn_implementation", None)
    adapter.model.config._attn_implementation = "eager"
    handles = []
    try:
        handles = install(pos)
        with torch.no_grad():
            out = adapter.model(torch.tensor([ids]).to(adapter.device), output_attentions=True)
        return {int(L): out.attentions[int(L)][0, :, pos, :].float().cpu().numpy() for L in layers}
    finally:
        for h in handles:
            h.remove()
        if prev is not None:
            adapter.model.config._attn_implementation = prev
