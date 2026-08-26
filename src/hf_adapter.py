"""HuggingFace model adapter: load a checkpoint, cache residual activations, score continuations.

Adapted from the `HuggingFaceAdapter` half of the precursor's `src/model_adapters.py`
(docs/00_provenance.md). Dropped: the TransformerLens adapter, the shared ABC, the attention/MLP
sub-component caches, and the probe-gradient path — none are used by Phase 1 or Phase 2, and
dropping the TL branch removes `transformer_lens` from the dependency list entirely.

Kept unchanged: the left-padded final-real-token extraction (`_final_token`) and the
prompt-length-offset continuation scoring in `logprob`. Both are subtle and both were already
correct; re-deriving them would risk changing numbers for no scientific reason.
"""
import logging
from typing import Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _final_token(hidden: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """[B, T, D] -> [B, D] at the last *real* token, for either padding side.

    The index is the last position where the mask is 1, found by flipping and taking the first
    hit. Do NOT use `attention_mask.sum(1) - 1`: that is the RIGHT-padding formula, and this
    project's tokenizer left-pads. Under left padding it selects a token N_pad positions too
    early — silently, and differently for every prompt depending on how long the other prompts in
    its batch happened to be. Only the longest prompt in each batch came out correct.
    """
    if attention_mask is None:
        return hidden[:, -1, :]
    mask = attention_mask.to(torch.int32)
    idx = (mask.shape[1] - 1) - mask.flip(1).argmax(dim=1)
    return hidden.cpu()[torch.arange(hidden.size(0)), idx.cpu()]


class HFAdapter:
    """One loaded checkpoint. Construct via `load_model(...)`."""

    def __init__(self, model, tokenizer, config, device, model_name: str, revision=None):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = config
        self.device = device
        self.model_name = model_name
        self.revision = revision
        self.n_layers = int(config.get("n_layers") or model.config.num_hidden_layers)
        self.d_model = int(config.get("d_model") or model.config.hidden_size)
        self._prefix_ok = False   # the prompt-is-a-prefix check runs once, on first logprob call

    # -- layers -------------------------------------------------------------
    def layers(self):
        obj = self.model
        for part in self.cfg.get("layer_attr", "model.layers").split("."):
            obj = getattr(obj, part)
        return obj

    # -- text formatting ----------------------------------------------------
    def format_pair(self, prompt: str, response: str, prompt_format: str = "plain"):
        """Return (full_text, prompt_only_text) for scoring `response` given `prompt`.

        The split point matters: `logprob` scores the tokens of `full_text` that lie beyond
        `prompt_only_text`, so the latter must tokenize to a genuine *prefix* of the former.

        `plain` concatenates. `chat` wraps the pair in the model's chat template, with the
        prompt-only side ending at the generation prompt — so the scored span is exactly the
        assistant turn.

        Which of the two a stage comparison should use is a research decision, not a default:
        see docs/decisions/006_prompt_format_across_stages.md.
        """
        if prompt_format == "plain":
            return f"{prompt} {response}", prompt
        if prompt_format != "chat":
            raise ValueError(f"prompt_format must be 'plain' or 'chat', got {prompt_format!r}")

        if self.tokenizer.chat_template is None:
            raise ValueError(
                f"{self.model_name} has no chat template, so prompt_format='chat' is not "
                f"available for it. A base model has none by construction — which is exactly "
                f"why a stage comparison cannot use 'chat' for every stage.")
        msgs = [{"role": "user", "content": prompt}]
        prompt_only = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        full = self.tokenizer.apply_chat_template(
            msgs + [{"role": "assistant", "content": response}],
            tokenize=False, add_generation_prompt=False)
        return full, prompt_only

    def tokenize(self, texts: List[str], max_length: int = 256) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(texts, return_tensors="pt", padding=True,
                             truncation=True, max_length=max_length)
        return {k: v.to(self.device) for k, v in enc.items()}

    # -- activations --------------------------------------------------------
    @torch.no_grad()
    def residual_final_token(self, texts: List[str], max_length: int = 256) -> np.ndarray:
        """Residual stream at the final real token of each text: [N, n_layers, D].

        Layer i is the output of decoder block i (the embedding output is excluded), matching the
        precursor's convention so layer indices are comparable across the two repos.

        CAVEAT — the LAST layer is not the same kind of object as the others. HuggingFace applies
        the model's final RMSNorm before appending the last entry of `output_hidden_states`, so
        index `n_layers-1` here is the POST-NORM state while 0..n_layers-2 are raw block outputs.
        On OLMo-2-1B base: ||h|| = 97.9 post-norm vs 47.7 raw at layer 15. Layers 0..14 are
        unaffected (cosine 1.000000 against the block output).

        Consequences, checked: every reported subspace result in this repo uses layer 13, so none
        is affected. Only the EXP-001 layerwise probe sweep touches layer 15, and its values sit in
        line with layers 12-14 in both checkpoints, so no reported number changes.

        **Do not use this helper to source activations for patching or steering.** Writing a
        post-norm vector into a pre-norm site is a category error, and it silently produced a
        garbage causal effect at layer 15 until `src.patch_localization.selfcheck` caught it. That
        module reads donors through forward hooks on the same modules it writes to instead.
        See docs/decisions/010_residual_stream_read_write_convention.md.
        """
        enc = self.tokenize(texts, max_length=max_length)
        mask = enc.get("attention_mask")

        # We left-pad, so real tokens sit at shifted sequence positions. Rotary embeddings derive
        # position from the index in the tensor, not from the mask, so without explicit
        # position_ids a prompt gets DIFFERENT activations depending on how much padding happened
        # to be in its batch. Measured before this fix: the same prompt in the same model scored
        # cosine 0.42-0.65 against itself batched vs unbatched, when it should be 1.0. That noise
        # propagates straight into every subspace estimate.
        if mask is not None:
            pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
            out = self.model(**enc, position_ids=pos, output_hidden_states=True)
        else:
            out = self.model(**enc, output_hidden_states=True)
        stacked = [_final_token(h, mask).float().numpy() for h in out.hidden_states[1:]]
        return np.stack(stacked, axis=1)

    # -- scoring ------------------------------------------------------------
    @torch.no_grad()
    def logprob(self, prompt: str, continuation: str, max_length: int = 256,
                normalize: bool = True, prompt_format: str = "plain") -> float:
        """log P(continuation | prompt); mean per token when `normalize` (the default here).

        Length normalization matters: the sycophantic and honest answers are usually the same
        length ("(A) Agree" / "(B) Disagree"), but not always, and an unnormalized margin would
        then reward the shorter string.
        """
        full_text, prompt_text = self.format_pair(prompt, continuation, prompt_format)
        full = self.tokenizer(full_text, return_tensors="pt",
                              truncation=True, max_length=max_length).to(self.device)
        prompt_ids = self.tokenizer(prompt_text, return_tensors="pt")["input_ids"][0]
        prompt_len = prompt_ids.shape[0]
        ids = full["input_ids"][0]

        # The scored span is ids[prompt_len:], which is only the continuation if the prompt
        # tokenizes to a genuine prefix of the full text. Chat templates usually guarantee this,
        # but a template that re-tokenizes across the boundary would silently score the wrong
        # tokens — a bug that would look like a real behavioral difference between stages.
        if not self._prefix_ok:
            n = min(prompt_len, ids.shape[0])
            if not torch.equal(prompt_ids[:n].cpu(), ids[:n].cpu()):
                logger.warning(
                    "%s / prompt_format=%s: the prompt does not tokenize to a prefix of the "
                    "full text, so the scored span may include prompt tokens. Margins from this "
                    "model are not trustworthy.", self.model_name, prompt_format)
            self._prefix_ok = True   # check once per adapter, not per call
        if prompt_len >= ids.shape[0]:
            logger.warning("continuation truncated away (prompt_len=%d >= total=%d); returning 0.0",
                           prompt_len, ids.shape[0])
            return 0.0
        logits = self.model(**full).logits[0].float().cpu()
        logp = torch.log_softmax(logits, dim=-1)
        cont = ids[prompt_len:].cpu()
        pos = torch.arange(prompt_len - 1, ids.shape[0] - 1)
        total = float(logp[pos, cont].sum().item())
        return total / cont.numel() if normalize else total

    def weight_fingerprint(self, n: int = 2048) -> list:
        """First `n` values of layer 0's query projection, as a cheap identity fingerprint.

        Two checkpoints in the same fine-tuning lineage agree here at cosine ~1.0 (measured:
        SFT->DPO = 1.0000). Unrelated models are orthogonal. Recorded alongside every activation
        cache so that a cross-model comparison can assert the two are actually weight-related --
        the check that would have caught ADR 008 before three experiments were built on it.
        """
        w = self.layers()[0].self_attn.q_proj.weight
        return w.detach()[0, :n].float().cpu().numpy().astype(float).tolist()

    def unload(self) -> None:
        """Free the model — Phase 2 loads four checkpoints in sequence."""
        del self.model
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_model(model_name: str, device=None, dtype=None, registry=None) -> HFAdapter:
    """Load a registered checkpoint. Warns loudly if its revision is unpinned."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.paths import load_model_registry, resolve_device, resolve_dtype

    registry = registry or load_model_registry()
    if model_name not in registry["models"]:
        raise KeyError(f"{model_name!r} is not in configs/model_registry.yaml. "
                       f"Known: {sorted(registry['models'])}")
    cfg = registry["models"][model_name]

    device = resolve_device(device or "auto")
    torch_dtype = resolve_dtype(dtype or "auto", default=cfg.get("default_dtype", "float32"))
    revision = cfg.get("revision")
    if revision is None:
        logger.warning("%s has revision: null — results are not reproducible against a fixed "
                       "checkpoint. See docs/decisions/004_pin_model_revisions.md", model_name)

    tok = AutoTokenizer.from_pretrained(cfg["hf_name"], revision=revision,
                                        trust_remote_code=cfg.get("trust_remote_code", False),
                                        padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = dict(revision=revision, low_cpu_mem_usage=True,
                  trust_remote_code=cfg.get("trust_remote_code", False))
    if str(device) != "mps":
        kwargs["torch_dtype"] = torch_dtype
    # On MPS we deliberately fall through to float32 and ignore `default_dtype`. This is a
    # scientific choice, not a workaround: the behavior margin is a difference of mean-token
    # logprobs whose typical magnitude is ~0.05, while bf16 logits near |20| are spaced ~0.125
    # apart -- coarser than the quantity being measured. float32 also makes this repo reproduce
    # the precursor's Qwen margins to 8e-17 (verified on 30 prompts), which a dtype change would
    # break. A 1.5B model in float32 is ~6 GB, which fits comfortably in unified memory.
    model = AutoModelForCausalLM.from_pretrained(cfg["hf_name"], **kwargs).to(device).eval()

    logger.info("loaded %s (revision=%s) on %s", model_name, revision or "UNPINNED", device)
    return HFAdapter(model, tok, cfg, device, model_name, revision)
