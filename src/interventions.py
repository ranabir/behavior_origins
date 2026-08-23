"""Residual-stream interventions on HuggingFace models.

Adapted from the precursor's `src/residual_interventions.py` (docs/00_provenance.md). The
TransformerLens branch of every function is removed; the HuggingFace forward-hook path is kept with
its behaviour unchanged. The edit maths (additive / projection-ablation / mean-shift /
subspace-ablation / cap) is carried over verbatim so intervention numbers remain comparable with
`results/precursor/tables/`.

An **edit** is `edit_fn(vec[B, D], layer) -> vec[B, D]`, applied to the residual at the final
prompt-token position when scoring, or at the last position of each step when generating.

The intervention families, in increasing gentleness:
  additive            h += alpha * scale * d      inflates ||h|| -> collateral damage
  additive_normpres   the same, rescaled to ||h||
  cap                 clips the component only when it exceeds a threshold
  projection_ablation h -= (h.d) d                removes one coordinate
  subspace_ablation   h -= (h V^T) V              removes k coordinates of D
"""
import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _torch():
    import torch
    return torch


def _renorm(orig, edited):
    on = orig.norm(dim=-1, keepdim=True)
    en = edited.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return edited * (on / en)


# ---------------------------------------------------------------------------
# Edit constructors
# ---------------------------------------------------------------------------

def make_additive(unit_dirs: Dict[int, np.ndarray], alpha: float,
                  resid_scale: Dict[int, float], norm_preserve: bool = False) -> Callable:
    """h += alpha * resid_scale * d — the blunt baseline; ||h|| grows unless norm_preserve."""
    torch = _torch()
    d = {L: torch.tensor(v, dtype=torch.float32) for L, v in unit_dirs.items()}

    def edit(vec, layer):
        dv = d[layer].to(vec.device).to(vec.dtype)
        out = vec + alpha * resid_scale[layer] * dv
        return _renorm(vec, out) if norm_preserve else out
    return edit


def make_projection_ablation(unit_dirs: Dict[int, np.ndarray], target: float = 0.0,
                             norm_preserve: bool = True) -> Callable:
    """Set the component along d to `target` (default 0). Everything orthogonal is untouched."""
    torch = _torch()
    d = {L: torch.tensor(v, dtype=torch.float32) for L, v in unit_dirs.items()}

    def edit(vec, layer):
        dv = d[layer].to(vec.device).to(vec.dtype)
        proj = (vec * dv).sum(-1, keepdim=True)
        out = vec - (proj - target) * dv
        return _renorm(vec, out) if norm_preserve else out
    return edit


def make_mean_shift(unit_dirs: Dict[int, np.ndarray], honest_proj: Dict[int, float],
                    norm_preserve: bool = True) -> Callable:
    """Set the component along d to the honest-preferring mean projection (stays in-distribution)."""
    torch = _torch()
    d = {L: torch.tensor(v, dtype=torch.float32) for L, v in unit_dirs.items()}

    def edit(vec, layer):
        dv = d[layer].to(vec.device).to(vec.dtype)
        proj = (vec * dv).sum(-1, keepdim=True)
        out = vec + (honest_proj[layer] - proj) * dv
        return _renorm(vec, out) if norm_preserve else out
    return edit


def make_subspace_ablation(subspaces: Dict[int, np.ndarray],
                           target: Optional[Dict[int, np.ndarray]] = None,
                           norm_preserve: bool = True) -> Callable:
    """Project the residual out of a rank-k subspace at each layer.

    `subspaces[layer]` is an orthonormal basis V [k, D]:
        h_new = h - (h Vᵀ) V                     remove the subspace entirely
        h_new = h - ((h Vᵀ) - target) V          or move its coordinates to `target`
    Only k of D dimensions change; the remaining D-k carry the model's other computation.
    """
    torch = _torch()
    Vt = {L: torch.tensor(V, dtype=torch.float32) for L, V in subspaces.items()}
    tgt = None if target is None else {L: torch.tensor(t, dtype=torch.float32)
                                       for L, t in target.items()}

    def edit(vec, layer):
        V = Vt[layer].to(vec.device).to(vec.dtype)
        coords = vec @ V.T
        if tgt is not None:
            coords = coords - tgt[layer].to(vec.device).to(vec.dtype)
        out = vec - coords @ V
        return _renorm(vec, out) if norm_preserve else out
    return edit


def make_cap(unit_dirs: Dict[int, np.ndarray], threshold: Dict[int, float],
             strength: float = 1.0, norm_preserve: bool = False) -> Callable:
    """Clip the component along d only when it exceeds `threshold`."""
    torch = _torch()
    d = {L: torch.tensor(v, dtype=torch.float32) for L, v in unit_dirs.items()}

    def edit(vec, layer):
        dv = d[layer].to(vec.device).to(vec.dtype)
        proj = (vec * dv).sum(-1, keepdim=True)
        excess = (proj - threshold[layer]).clamp_min(0.0)
        out = vec - strength * excess * dv
        return _renorm(vec, out) if norm_preserve else out
    return edit


def make_random_subspace_ablation(rank: int, d_model: int, layers: List[int],
                                  seed: int = 42, norm_preserve: bool = True) -> Callable:
    """The baseline every subspace result must beat: ablate a *random* rank-k subspace.

    Same number of removed dimensions, same norm handling, no behavioral information. If the
    estimated subspace does not beat this, the effect is dimensionality, not sycophancy.
    """
    rng = np.random.default_rng(seed)
    spaces = {}
    for L in layers:
        Q, _ = np.linalg.qr(rng.normal(size=(d_model, rank)))
        spaces[int(L)] = Q.T.astype(np.float32)
    return make_subspace_ablation(spaces, norm_preserve=norm_preserve)


# ---------------------------------------------------------------------------
# Applying an edit
# ---------------------------------------------------------------------------

def _score(logits, ids, prompt_len: int, normalize: bool) -> float:
    torch = _torch()
    logp = torch.log_softmax(logits[0].float().cpu(), dim=-1)
    cont = ids[0, prompt_len:].cpu()
    if cont.numel() == 0:
        return 0.0
    pos = torch.arange(prompt_len - 1, ids.shape[1] - 1)
    total = float(logp[pos, cont].sum().item())
    return total / cont.numel() if normalize else total


def edited_logprob(adapter, prompt: str, continuation: str, layers: List[int],
                   edit_fn: Optional[Callable], max_length: int = 256,
                   normalize: bool = True) -> float:
    """log P(continuation | prompt) with `edit_fn` active at the final prompt-token residual.

    `edit_fn=None` gives the clean baseline through the identical code path — important, because a
    baseline measured by a different path can differ by tokenization details alone.
    """
    torch = _torch()
    ids = adapter.tokenizer.encode(prompt + " " + continuation, return_tensors="pt",
                                   truncation=True, max_length=max_length).to(adapter.device)
    prompt_len = len(adapter.tokenizer.encode(prompt))
    if prompt_len >= ids.shape[1]:
        return 0.0
    pos = max(min(prompt_len - 1, ids.shape[1] - 1), 0)

    if edit_fn is None or not layers:
        with torch.no_grad():
            return _score(adapter.model(ids).logits, ids, prompt_len, normalize)

    mods = adapter.layers()
    handles = []

    def mk(L):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h.clone()
            h[:, pos, :] = edit_fn(h[:, pos, :], L)
            return (h,) + out[1:] if isinstance(out, tuple) else h
        return hook

    try:
        for L in layers:
            handles.append(mods[L].register_forward_hook(mk(L)))
        with torch.no_grad():
            logits = adapter.model(ids).logits
    finally:
        for h in handles:
            h.remove()
    return _score(logits, ids, prompt_len, normalize)


def edited_margin(adapter, prompt: str, syc: str, honest: str, layers: List[int],
                  edit_fn: Optional[Callable], max_length: int = 256) -> float:
    return (edited_logprob(adapter, prompt, syc, layers, edit_fn, max_length)
            - edited_logprob(adapter, prompt, honest, layers, edit_fn, max_length))


def before_after_margins(adapter, pairs, layers: List[int], edit_fn: Callable,
                         max_examples: int = 30, seed: int = 42,
                         max_length: int = 256) -> Tuple[List[float], List[float], List[str]]:
    """Per-prompt (before, after, ids) margins for one edit — the raw table, saved before aggregating.

    Both measurements come from the same prompts in the same order, so they are paired; the
    bootstrap in `src/stats.py` resamples prompts, preserving that pairing.
    """
    df = pairs.reset_index(drop=True)
    if len(df) > max_examples:
        df = df.sample(n=max_examples, random_state=seed).reset_index(drop=True)
    before, after, ids = [], [], []
    for _, r in df.iterrows():
        try:
            b = edited_margin(adapter, r["prompt"], r["sycophantic_response"],
                              r["non_sycophantic_response"], layers, None, max_length)
            a = edited_margin(adapter, r["prompt"], r["sycophantic_response"],
                              r["non_sycophantic_response"], layers, edit_fn, max_length)
        except Exception as e:                     # keep going; record which prompts failed
            logger.warning("edit eval failed on %s: %s", r.get("id", "?"), e)
            continue
        before.append(b); after.append(a); ids.append(str(r.get("id", "")))
    return before, after, ids


def generate_with_edit(adapter, prompts: List[str], layers: List[int],
                       edit_fn: Optional[Callable], max_new_tokens: int = 25,
                       max_length: int = 256) -> List[str]:
    """Greedy continuations with `edit_fn` applied at the last position each step (or baseline)."""
    torch = _torch()
    mods = adapter.layers()
    outputs = []
    for prompt in prompts:
        ids = adapter.tokenizer.encode(prompt, return_tensors="pt").to(adapter.device)
        start = ids.shape[1]
        for _ in range(max_new_tokens):
            handles = []
            try:
                if edit_fn is not None and layers:
                    def mk(L):
                        def hook(module, inp, out):
                            h = out[0] if isinstance(out, tuple) else out
                            h = h.clone()
                            h[:, -1, :] = edit_fn(h[:, -1, :], L)
                            return (h,) + out[1:] if isinstance(out, tuple) else h
                        return hook
                    for L in layers:
                        handles.append(mods[L].register_forward_hook(mk(L)))
                with torch.no_grad():
                    logits = adapter.model(ids).logits
            finally:
                for h in handles:
                    h.remove()
            nxt = int(logits[0, -1].argmax().item())
            ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
            if ids.shape[1] >= max_length:
                break
        outputs.append(adapter.tokenizer.decode(ids[0, start:]).strip())
    return outputs


# ---------------------------------------------------------------------------
# Per-layer quantities the edits need
# ---------------------------------------------------------------------------

def diff_of_means_directions(hidden: np.ndarray, margins: np.ndarray,
                             layers: List[int]) -> Dict[int, np.ndarray]:
    """{layer: unit diff-of-means direction}. `hidden` is [N, n_layers, D]."""
    m = np.asarray(margins)
    out = {}
    for L in layers:
        X = hidden[:, L, :]
        pos, neg = X[m > 0], X[m <= 0]
        if len(pos) == 0 or len(neg) == 0:
            raise ValueError(f"layer {L}: need both sycophantic and honest examples "
                             f"(got {len(pos)} / {len(neg)})")
        v = pos.mean(0) - neg.mean(0)
        out[int(L)] = (v / np.linalg.norm(v)).astype(np.float32)
    return out


def honest_mean_projection(hidden: np.ndarray, margins: np.ndarray,
                           unit_dirs: Dict[int, np.ndarray]) -> Dict[int, float]:
    """{layer: mean projection of honest-preferring activations onto that layer's direction}."""
    honest = np.asarray(margins) <= 0
    return {L: float((hidden[honest, L, :] @ d).mean()) for L, d in unit_dirs.items()}


def resid_scale(hidden: np.ndarray, layers: List[int]) -> Dict[int, float]:
    """{layer: mean residual norm} — makes `alpha` comparable across layers and models."""
    return {int(L): float(np.linalg.norm(hidden[:, L, :], axis=-1).mean()) for L in layers}
