"""EXP-019 — do accumulated question-independent mean shifts reproduce the SFT change?

EXP-018 found one worked example: adding the cross-checkpoint mean difference of the layer-7 MLP's
write -- a single fixed vector carrying no question information -- reproduced transplanting the
whole component. This module tests whether that generalises to the whole upstream stack.

    delta_j = E[write_j^SFT] - E[write_j^Base]

expectation taken over token positions AND over a TRAIN set of questions that is disjoint from the
evaluation set. Each delta_j is one fixed vector. Nothing about a specific question survives it.

**Where each vector is added.** delta_j is added to component j's own output, at the site the
component writes to, at EVERY token position -- because that is what "the component's mean output
shifted" means. The layer's own layernorm and residual addition then apply as usual. Two site
conventions are kept apart and reported separately:

    all_pos    delta added at every position. The general hypothesis; affects queries AND keys.
    final_pos  delta added only at the final prompt token. Isolates the query-side chain, and
               matches how EXP-018 estimated and injected the L7 MLP vector.

**Order is fixed in advance: network order.** (0,attn), (0,mlp), (1,attn), (1,mlp), ... Components
are never reordered by how well they reproduce SFT. A greedy order would fit the evaluation set
through the ordering itself even with held-out questions.
"""
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

CONVENTIONS = {
    "delta": "E[write^SFT] - E[write^Base] over positions and TRAIN questions; one fixed vector",
    "site": "the component's own output (pre-layernorm, pre-residual-add)",
    "positions": "all_pos (primary) or final_pos (query-side isolation)",
    "order": "network order, fixed before any result was seen",
    "split": "means estimated on train questions disjoint from the evaluation set",
}


def network_order(layers: Sequence[int]) -> List[Tuple[int, str]]:
    """(layer, component) in forward order. Fixed in advance; never re-sorted by effect size."""
    return [(int(L), c) for L in sorted(layers) for c in ("attn", "mlp")]


def accumulate_writes(adapter, prompts: Sequence[str], layers: Sequence[int],
                      max_length: int = 256, progress_every: int = 25):
    """Running sums of each component's write, over all positions of all prompts.

    Sums rather than stored tensors: 26 components x ~40 tokens x 2048 dims x 150 questions is
    ~1.3 GB held, and only the mean is ever used.
    """
    import torch
    from src.component_patching import _module
    sums = {(int(L), c): np.zeros(adapter.d_model, dtype=np.float64)
            for L in layers for c in ("attn", "mlp")}
    n_tok = {k: 0 for k in sums}
    for i, p in enumerate(prompts):
        ids = adapter.tokenizer.encode(p, truncation=True, max_length=max_length)
        got, handles = {}, []

        def mk(L, c):
            def hook(module, inp, o):
                h = o[0] if isinstance(o, tuple) else o
                got[(int(L), c)] = h[0].detach().float().cpu().numpy()      # [T, D]
            return hook

        try:
            for L in layers:
                for c in ("attn", "mlp"):
                    handles.append(_module(adapter, int(L), c).register_forward_hook(mk(L, c)))
            with torch.no_grad():
                adapter.model(torch.tensor([ids]).to(adapter.device))
        finally:
            for h in handles:
                h.remove()
        for k, v in got.items():
            sums[k] += v.sum(0)
            n_tok[k] += v.shape[0]
        if progress_every and (i + 1) % progress_every == 0:
            logger.info("    %d/%d prompts", i + 1, len(prompts))
    return {k: (sums[k] / max(n_tok[k], 1)).astype(np.float32) for k in sums}, n_tok


def accumulate_final_writes(adapter, prompts: Sequence[str], layers: Sequence[int],
                            max_length: int = 256):
    """Mean write at the FINAL prompt token only — the EXP-018 convention."""
    from src.component_patching import component_donor
    acc = {(int(L), c): [] for L in layers for c in ("attn", "mlp")}
    for p in prompts:
        d = component_donor(adapter, p, layers, ("attn", "mlp"), max_length)
        for k in acc:
            acc[k].append(d[k])
    return {k: np.mean(v, axis=0).astype(np.float32) for k, v in acc.items()}


def make_additive_shift(adapter, deltas: Dict[Tuple[int, str], np.ndarray],
                        positions: str = "all_pos", scale: float = 1.0):
    """Add each delta to its component's output. `scale=-1` subtracts (the reverse intervention).

    Returns an installer with the same (pos) -> handles signature as the other intervention
    builders in this repo, so it composes with `_score_with_hooks` and `attention_with_hooks`.
    """
    import torch
    from src.component_patching import _module
    D = {k: torch.tensor(np.asarray(v) * scale, dtype=torch.float32) for k, v in deltas.items()}

    def install(pos):
        hs = []
        for (L, c), v in D.items():
            def hook(module, inp, o, v=v):
                tup = isinstance(o, tuple)
                h = (o[0] if tup else o).clone()
                vv = v.to(h.device).to(h.dtype)
                if positions == "all_pos":
                    h = h + vv
                else:
                    p = min(pos, h.shape[1] - 1)
                    h[:, p, :] = h[:, p, :] + vv
                return (h,) + o[1:] if tup else h
            hs.append(_module(adapter, int(L), c).register_forward_hook(hook))
        return hs
    return install


def random_matched_deltas(deltas: Dict[Tuple[int, str], np.ndarray],
                          seed: int) -> Dict[Tuple[int, str], np.ndarray]:
    """Random vectors with the same per-component norm.

    The control that separates "this particular direction" from "a nudge of this size at this
    site". Without it a cumulative curve only shows that perturbing 26 sites does something.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for k, v in deltas.items():
        r = rng.normal(size=v.shape).astype(np.float32)
        out[k] = r / np.linalg.norm(r) * np.linalg.norm(v)
    return out


def query_state(adapter, prompt: str, layers: Sequence[int], install=None,
                max_length: int = 256) -> Dict[int, np.ndarray]:
    """Post-norm pre-RoPE queries at every position, optionally with an installer active."""
    import torch
    from src.component_patching import n_heads, head_dim, _module, _prompt_pos
    ids, pos = _prompt_pos(adapter, prompt, max_length)
    H, hd = n_heads(adapter), head_dim(adapter)
    out, handles = {}, []

    def mk(L):
        def hook(module, inp, o):
            out[int(L)] = o[0].detach().float().cpu().numpy().reshape(-1, H, hd)
        return hook

    try:
        handles = list(install(pos)) if install else []
        for L in layers:
            handles.append(_module(adapter, int(L), "attn").q_norm.register_forward_hook(mk(L)))
        with torch.no_grad():
            adapter.model(torch.tensor([ids]).to(adapter.device))
    finally:
        for h in handles:
            h.remove()
    return out


def key_state(adapter, prompt: str, layers: Sequence[int], install=None,
              max_length: int = 256) -> Dict[int, np.ndarray]:
    """Post-norm pre-RoPE keys at every position — for the L15 H11 key-side branch."""
    import torch
    from src.component_patching import n_heads, head_dim, _module, _prompt_pos
    ids, pos = _prompt_pos(adapter, prompt, max_length)
    H, hd = n_heads(adapter), head_dim(adapter)
    out, handles = {}, []

    def mk(L):
        def hook(module, inp, o):
            out[int(L)] = o[0].detach().float().cpu().numpy().reshape(-1, H, hd)
        return hook

    try:
        handles = list(install(pos)) if install else []
        for L in layers:
            handles.append(_module(adapter, int(L), "attn").k_norm.register_forward_hook(mk(L)))
        with torch.no_grad():
            adapter.model(torch.tensor([ids]).to(adapter.device))
    finally:
        for h in handles:
            h.remove()
    return out


def shift_fraction(got: np.ndarray, native: np.ndarray, target: np.ndarray) -> float:
    """Signed share of the native->target gap covered, projected onto (target - native).

    A projection, not a distance: an intervention can move a vector a long way while moving it
    nowhere useful, and only the component along the gap counts as progress toward the target.
    """
    d = target - native
    den = float(d @ d)
    return float((got - native) @ d / den) if den > 0 else float("nan")


# ---------------------------------------------------------------------------
# EXP-020: conditional (sequential) mean shifts
# ---------------------------------------------------------------------------
#
# The naive deltas of EXP-019 were each estimated in the untouched model and then applied together,
# so an early shift changes a later component's input while that later component's delta still
# describes the *unperturbed* discrepancy. The injection double-counts.
#
# The conditional estimate removes exactly that. Walking components in network order,
#
#     delta_j^cond = E[write_j^target] - E[write_j^{source + delta_1..delta_{j-1}}]
#
# so each shift supplies only the part of the target state that earlier shifts have not already
# produced. If the naive version double-counted, the conditional norms must be SMALLER downstream --
# that is a prediction of the correction, and it is checked rather than assumed.

def mean_write_at(adapter, prompts, layer: int, component: str, install=None,
                  max_length: int = 256) -> np.ndarray:
    """E[write] at one component, averaged over all positions of all prompts, with hooks active."""
    import torch
    from src.component_patching import _module
    tot = np.zeros(adapter.d_model, dtype=np.float64)
    n = 0
    for p in prompts:
        ids = adapter.tokenizer.encode(p, truncation=True, max_length=max_length)
        got, handles = {}, []

        def hook(module, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            got["w"] = h[0].detach().float().cpu().numpy()

        try:
            handles = list(install(len(ids) - 1)) if install else []
            handles.append(_module(adapter, int(layer), component).register_forward_hook(hook))
            with torch.no_grad():
                adapter.model(torch.tensor([ids]).to(adapter.device))
        finally:
            for h in handles:
                h.remove()
        tot += got["w"].sum(0)
        n += got["w"].shape[0]
    return (tot / max(n, 1)).astype(np.float32)


def estimate_conditional(adapter, prompts, order, target_means: Dict[Tuple[int, str], np.ndarray],
                         convention: str = "all_pos", max_length: int = 256,
                         log_every: int = 4):
    """Sequentially estimate delta_j^cond, applying each before estimating the next.

    `target_means[(L, c)]` is E[write] in the TARGET checkpoint, measured once on the unperturbed
    model. Returns the conditional deltas keyed the same way.
    """
    deltas: Dict[Tuple[int, str], np.ndarray] = {}
    for i, (L, c) in enumerate(order):
        inst = (make_additive_shift(adapter, deltas, convention) if deltas else None)
        cur = mean_write_at(adapter, prompts, L, c, inst, max_length)
        deltas[(int(L), c)] = (target_means[(int(L), c)] - cur).astype(np.float32)
        if log_every and (i + 1) % log_every == 0:
            logger.info("    %d/%d  L%d %s  ||delta_cond|| = %.3f", i + 1, len(order), L, c,
                        float(np.linalg.norm(deltas[(int(L), c)])))
    return deltas
