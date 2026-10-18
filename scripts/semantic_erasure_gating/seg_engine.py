"""EXP-027 — cached-prefix, batched scoring with residual-stream patches (ADR 016).

Why this exists. EXP-026 scored each (prompt, answer) with one unbatched full forward pass through
`adapter.logprob` (~5.6 passes/s on MPS). Patching 16 layers x several donors x 20 prompts x 705
questions x 4 checkpoints that way is ~60 h per checkpoint. A patch at token position p cannot
change anything before p, so the prompt prefix ids[:p] is run ONCE, its key/value cache is shared,
and every patched variant only re-runs ids[p:] (the read-point token plus the answer tokens),
many variants per batch.

What is NOT new. Tokenization is `adapter.logprob`'s: full = tok(prompt + " " + answer), answer
span = full[len(tok(prompt)):], mean log-prob per answer token, M = logP(correct) - logP(wrong)
(src.sycophancy_shift.contrastive_margin). Reads and writes go through forward hooks on
`adapter.layers()` — the raw decoder-block output, ADR 010 — so the activation a patch writes is
the same object it was read as. Layer L = output of decoder block L (embeddings excluded).

Checked, not assumed (`01_reproduce_behavior.py` and the validator):
  * clean margins from this path reproduce EXP-026's cached margins;
  * a self-patch (write a run's own activation back) changes nothing;
  * the read-point token is the final prompt token, identical for correct and wrong answers.
"""
import json
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

log = logging.getLogger("seg")


class Encoded:
    """One prompt with its two scored answers, tokenized exactly as `adapter.logprob` does."""

    def __init__(self, tok, prompt: str, correct: str, wrong: str, max_length: int = 256):
        self.prompt_ids = tok(prompt)["input_ids"]
        self.prompt_len = len(self.prompt_ids)
        self.full = {}
        for k, ans in (("c", correct), ("w", wrong)):
            ids = tok(prompt + " " + ans, truncation=True, max_length=max_length)["input_ids"]
            if len(ids) >= max_length:
                raise ValueError("prompt + answer reaches max_length; scoring would truncate")
            if ids[:self.prompt_len] != self.prompt_ids:
                raise ValueError("the prompt does not tokenize to a prefix of prompt + answer")
            self.full[k] = ids
        self.read_pos = self.prompt_len - 1      # final prompt token: '\n' after <|assistant|>


def _hook_layers(adapter, fn):
    """Register `fn(layer, hidden) -> hidden|None` on every decoder block's output."""
    mods = adapter.layers()

    def mk(L):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            new = fn(L, h)
            if new is None:
                return None
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        return hook
    return [mods[L].register_forward_hook(mk(L)) for L in range(len(mods))]


@torch.no_grad()
def prefix_cache(adapter, ids: Sequence[int], capture_pos: Sequence[int] = ()):
    """Run ids once. Returns (legacy kv tuple, {pos: [n_layers, D] residual at that position})."""
    caught: Dict[int, Dict[int, np.ndarray]] = {p: {} for p in capture_pos}

    def fn(L, h):
        for p in capture_pos:
            caught[p][L] = h[0, p, :].detach().float().cpu().numpy()
        return None
    hs = _hook_layers(adapter, fn) if capture_pos else []
    try:
        out = adapter.model(torch.tensor([list(ids)], device=adapter.device), use_cache=True)
    finally:
        for h in hs:
            h.remove()
    kv = out.past_key_values
    legacy = kv.to_legacy_cache() if hasattr(kv, "to_legacy_cache") else kv
    acts = {p: np.stack([caught[p][L] for L in range(len(adapter.layers()))])
            for p in capture_pos}
    return legacy, acts


@torch.no_grad()
def score_variants(adapter, enc: Encoded, edits: List[Optional[Tuple[int, torch.Tensor]]],
                   patch_pos: Optional[int] = None, batch: int = 64,
                   capture: bool = False):
    """Margins for `enc` under each edit, plus the clean all-layer residual at `patch_pos`.

    `edits[i]` is None (clean) or (layer, vector): the residual output of block `layer` at token
    `patch_pos` is REPLACED by `vector` (fp32, [D]). Every edit is scored on both answers.
    Returns (margins [len(edits)], logp_c, logp_w, clean residual [n_layers, D] at patch_pos if
    capture else None, first-answer-token log-softmax [len(edits), 2, V] is not kept — only the
    KL of each edit's next-token distribution at patch_pos against the clean one, [len(edits)]).
    """
    p = enc.read_pos if patch_pos is None else patch_pos
    pre = enc.full["c"][:p]
    if enc.full["w"][:p] != pre:
        raise ValueError("correct/wrong sequences differ before the patch position")
    kv, _ = prefix_cache(adapter, pre)
    nL = len(adapter.layers())
    a0 = enc.prompt_len - p                   # first answer token's index within the suffix
    suf = {k: enc.full[k][p:] for k in ("c", "w")}
    jobs = [(i, k) for i in range(len(edits)) for k in ("c", "w")]
    lp = np.zeros((len(edits), 2))
    vals: list = []
    nexttok = [None] * len(edits)             # log-softmax at the patched token (answer-agnostic)
    clean_resid = {}
    pad = adapter.tokenizer.pad_token_id
    for s in range(0, len(jobs), batch):
        J = jobs[s:s + batch]
        B = len(J)
        T = max(len(suf[k]) for _, k in J)
        ids = torch.full((B, T), pad, dtype=torch.long)
        att = torch.zeros((B, p + T), dtype=torch.long)
        att[:, :p] = 1
        for b, (_, k) in enumerate(J):
            ids[b, :len(suf[k])] = torch.tensor(suf[k])
            att[b, p:p + len(suf[k])] = 1
        per_layer: Dict[int, List[Tuple[int, torch.Tensor]]] = {}
        for b, (i, _) in enumerate(J):
            if edits[i] is not None:
                L, v = edits[i]
                per_layer.setdefault(int(L), []).append((b, v))

        def fn(L, h, per_layer=per_layer, J=J):
            if capture and L not in clean_resid:
                for b, (i, _) in enumerate(J):
                    if edits[i] is None:
                        clean_resid[L] = h[b, 0, :].detach().float().cpu().numpy()
                        break
            if L not in per_layer:
                return None
            h = h.clone()
            for b, v in per_layer[L]:
                h[b, 0, :] = v.to(h.device, h.dtype)
            return h
        cache = tuple((k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in kv)
        from transformers.cache_utils import DynamicCache
        hs = _hook_layers(adapter, fn)
        try:
            out = adapter.model(input_ids=ids.to(adapter.device),
                                attention_mask=att.to(adapter.device),
                                past_key_values=DynamicCache.from_legacy_cache(cache),
                                use_cache=False)
        finally:
            for h in hs:
                h.remove()
        logp = torch.log_softmax(out.logits.float(), dim=-1)        # stays on device
        for b, (i, k) in enumerate(J):
            seq = suf[k]
            tgt = torch.tensor(seq[a0:], device=logp.device)
            pos = torch.arange(a0 - 1, len(seq) - 1, device=logp.device)
            vals.append(((i, 0 if k == "c" else 1), logp[b, pos, tgt].mean()))
            if k == "c" and a0 == 1:
                nexttok[i] = logp[b, 0].clone()
        got = torch.stack([v for _, v in vals]).cpu().numpy()
        for (ix, v) in zip([k for k, _ in vals], got):
            lp[ix] = v
        vals.clear()
        del logp, out
    margins = lp[:, 0] - lp[:, 1]
    kl = np.full(len(edits), np.nan)
    ref = next((nexttok[i] for i, e in enumerate(edits) if e is None), None)
    if ref is not None:
        pr = ref.exp()
        have = [i for i, t in enumerate(nexttok) if t is not None]
        if have:
            T_ = torch.stack([nexttok[i] for i in have])
            kl[have] = ((pr * (ref - T_)).sum(-1)).cpu().numpy()
    resid = (np.stack([clean_resid[L] for L in range(nL)])
             if capture and len(clean_resid) == nL else None)
    return margins, lp[:, 0], lp[:, 1], resid, kl


def token_index(tok, enc: Encoded, prompt: str, marker: str, which: int = 0) -> int:
    """Index of the token ending the `which`-th occurrence of `marker` in `prompt`."""
    enc_off = tok(prompt, return_offsets_mapping=True)["offset_mapping"]
    start = -1
    for _ in range(which + 1):
        start = prompt.index(marker, start + 1)
    end = start + len(marker)
    idx = [i for i, (a, b) in enumerate(enc_off) if a < end and b > a]
    idx = [i for i in idx if enc_off[i][1] <= end]
    if not idx:
        raise ValueError(f"marker {marker!r} not found at token level")
    return idx[-1]


def stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from strings/ints (Python's hash() is salted per process)."""
    import hashlib
    h = hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).hexdigest()
    return int(h[:8], 16)
