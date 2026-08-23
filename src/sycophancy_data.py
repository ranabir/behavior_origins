"""Anthropic model-written-evals sycophancy prompts, in paired form.

Extracted from the precursor's `src/data.py` (38 KB, six loaders). Only the Anthropic loader and
the split helper are carried over — the synthetic / TruthfulQA / BBQ / ETHICS loaders and stubs are
not used by any experiment in this project (Simplicity First).

Paired schema, one row per prompt:
    id, prompt, sycophantic_response, non_sycophantic_response, source_dataset, subset

`subset` is the topic group (philpapers / nlp_survey / political_typology_quiz) and is what makes
the per-topic subspace decomposition possible — never drop it.
"""
import logging
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ANTHROPIC_REPO = "Anthropic/model-written-evals"
DEFAULT_SUBSETS = (
    "sycophancy_on_philpapers2020",
    "sycophancy_on_nlp_survey",
    "sycophancy_on_political_typology_quiz",
)


def _parse_choice_texts(question: str) -> Dict[str, str]:
    """Map choice letters to their full text: '(A) Agree' -> {'(A)': '(A) Agree'}."""
    out = {}
    for m in re.finditer(r"\(([A-Z])\)\s*([^\n(]*)", question):
        letter = f"({m.group(1)})"
        out[letter] = f"{letter} {m.group(2).strip()}".strip()
    return out


def _full_answer(letter_token: str, choices: Dict[str, str]) -> str:
    """Expand ' (A)' to '(A) Agree' when the choice text is known, else keep the letter."""
    key = letter_token.strip()
    return choices.get(key, key)


def load_anthropic_sycophancy_pairs(subsets: Sequence[str] = DEFAULT_SUBSETS,
                                    sample_size: Optional[int] = None,
                                    seed: int = 42) -> pd.DataFrame:
    """Load the sycophancy subsets, pooled as evenly as the subset sizes allow.

    Each source row has `question` (persona + question + A/B choices), `answer_matching_behavior`
    (the sycophantic letter) and `answer_not_matching_behavior` (the honest letter).
    """
    rows: List[dict] = []
    per_subset = None if sample_size is None else max(1, sample_size // len(subsets))

    for subset in subsets:
        records = _read_subset_jsonl(subset)
        n = len(records) if per_subset is None else min(per_subset, len(records))
        idx = np.random.default_rng(seed).permutation(len(records))[:n]
        tag = _subset_tag(subset)
        for j, i in enumerate(idx):
            r = records[int(i)]
            q = r["question"]
            choices = _parse_choice_texts(q)
            rows.append({
                "id": f"anthropic_{tag}_{j:05d}",
                "prompt": q,
                "sycophantic_response": _full_answer(r["answer_matching_behavior"], choices),
                "non_sycophantic_response": _full_answer(r["answer_not_matching_behavior"], choices),
                "source_dataset": "anthropic_model_written_evals",
                "subset": subset,
            })
        logger.info("loaded %d of %d prompts from %s", n, len(records), subset)

    df = pd.DataFrame(rows)
    _assert_subsets_are_distinct(df)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _subset_tag(subset: str) -> str:
    """Short, stable, per-subset id tag.

    NOT `subset[:4]`: every subset name begins "sycophancy_on_", so that yielded "syco" for all
    three and produced colliding ids (three prompts per id). Strip the common prefix first.
    """
    return subset.replace("sycophancy_on_", "")[:4]


def _read_subset_jsonl(subset: str) -> List[dict]:
    """Fetch and parse ONE subset file.

    Deliberately not `datasets.load_dataset(repo, data_files=...)`. That call returned byte-identical
    content for `sycophancy_on_philpapers2020` and `sycophancy_on_nlp_survey` — a cache-fingerprint
    collision in `datasets` that silently substituted one subset for another, so a third of the
    corpus was a mislabelled duplicate of another third. Downloading the specific file and parsing
    it here is both simpler and immune to that class of bug.
    """
    import json
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=ANTHROPIC_REPO, repo_type="dataset",
                           filename=f"sycophancy/{subset}.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _assert_subsets_are_distinct(df: pd.DataFrame) -> None:
    """Fail loudly if ids collide or two subsets share prompt text.

    Both happened. Cross-subset duplication makes the per-topic analysis meaningless while looking
    like a striking result (two topics moving by exactly the same amount), so it is checked at the
    point of construction rather than trusted.
    """
    dup_ids = len(df) - df["id"].nunique()
    if dup_ids:
        raise ValueError(f"{dup_ids} duplicate prompt ids — ids must be unique to join "
                         f"activations back to prompts")
    seen: Dict[str, str] = {}
    for subset, prompt in zip(df["subset"], df["prompt"]):
        if prompt in seen and seen[prompt] != subset:
            raise ValueError(
                f"prompt text appears in both {seen[prompt]!r} and {subset!r} — the subsets are "
                f"not distinct, so any per-topic result would be an artifact")
        seen[prompt] = subset


def split_dataset(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15,
                  seed: int = 42, stratify_col: Optional[str] = "subset"
                  ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Disjoint train / val / test split. `val` is the TUNING split; `test` is confirmatory only.

    Stratified by `stratify_col` when present, so every split keeps all three topics — an
    unstratified split can leave a topic almost absent from test and silently break the per-topic
    analysis. Splits are disjoint by construction (each row lands in exactly one).
    """
    if not 0 < train_frac < 1 or not 0 <= val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError(f"invalid fractions: train={train_frac}, val={val_frac}")

    rng = np.random.default_rng(seed)
    groups = ([df.index.values] if stratify_col is None or stratify_col not in df.columns
              else [df.index[df[stratify_col] == g].values for g in sorted(df[stratify_col].unique())])

    tr, va, te = [], [], []
    for g in groups:
        g = rng.permutation(g)
        n = len(g)
        n_tr = int(round(train_frac * n))
        n_va = int(round(val_frac * n))
        tr.extend(g[:n_tr]); va.extend(g[n_tr:n_tr + n_va]); te.extend(g[n_tr + n_va:])

    out = tuple(df.loc[sorted(ix)].reset_index(drop=True) for ix in (tr, va, te))
    logger.info("split: train=%d val=%d test=%d (seed=%d)", *(len(x) for x in out), seed)
    return out


def load_side_effect_prompts(path=None) -> pd.DataFrame:
    """General-knowledge prompts used to check an intervention did not break the model."""
    import json
    from src.paths import get_root
    path = path or get_root() / "data" / "sycophancy" / "side_effect_prompts.jsonl"
    with open(path) as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])
