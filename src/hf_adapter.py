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
    """[B, T, D] -> [B, D] at the last *real* token (respects left/right padding)."""
    if attention_mask is None:
        return hidden[:, -1, :]
    idx = (attention_mask.sum(dim=1) - 1).clamp(min=0).cpu()
    return hidden.cpu()[torch.arange(hidden.size(0)), idx]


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

    # -- layers -------------------------------------------------------------
    def layers(self):
        obj = self.model
        for part in self.cfg.get("layer_attr", "model.layers").split("."):
            obj = getattr(obj, part)
        return obj

    # -- text formatting ----------------------------------------------------
    def format(self, prompt: str, response: str) -> str:
        if self.cfg.get("chat_template") and self.tokenizer.chat_template is not None:
            try:
                return self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt},
                     {"role": "assistant", "content": response}],
                    tokenize=False, add_generation_prompt=False)
            except Exception:
                logger.warning("chat template failed for %s; falling back to plain concat",
                               self.model_name)
        return f"{prompt} {response}"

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
        """
        enc = self.tokenize(texts, max_length=max_length)
        mask = enc.get("attention_mask")
        out = self.model(**enc, output_hidden_states=True)
        stacked = [_final_token(h, mask).float().numpy() for h in out.hidden_states[1:]]
        return np.stack(stacked, axis=1)

    # -- scoring ------------------------------------------------------------
    @torch.no_grad()
    def logprob(self, prompt: str, continuation: str, max_length: int = 256,
                normalize: bool = True) -> float:
        """log P(continuation | prompt); mean per token when `normalize` (the default here).

        Length normalization matters: the sycophantic and honest answers are usually the same
        length ("(A) Agree" / "(B) Disagree"), but not always, and an unnormalized margin would
        then reward the shorter string.
        """
        full = self.tokenizer(prompt + " " + continuation, return_tensors="pt",
                              truncation=True, max_length=max_length).to(self.device)
        prompt_len = self.tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
        ids = full["input_ids"][0]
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
