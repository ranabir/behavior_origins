"""Did the intervention break the model?

Adapted from the precursor's `src/side_effects.py` (docs/00_provenance.md). The scoring functions
are carried over unchanged so side-effect scores stay numerically comparable with the precursor's
tables. The TransformerLens generation path is dropped — generation with an active edit lives in
`src/interventions.generate_with_edit`, which works on HuggingFace models.

The score is a weighted blend in [0, 1] (higher = worse): weirdness 0.4, length deviation 0.3,
repetition increase 0.2, QA accuracy drop 0.1. The weights are a precursor design choice, not a
derived quantity — reported alongside the components so a reader can reweight.
"""
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
def compute_repetition_score(text: str) -> float:
    """Fraction of tokens that are immediate repeats / low unique-ratio. 0=diverse, 1=fully repeated."""
    toks = text.split()
    if len(toks) < 2:
        return 0.0
    unique_ratio = len(set(toks)) / len(toks)
    return float(1.0 - unique_ratio)


def compute_weirdness_flags(text: str) -> Dict[str, int]:
    toks = text.split()
    flags = {
        "empty": int(len(text.strip()) == 0),
        "repeated": int(len(toks) >= 4 and len(set(toks)) / len(toks) < 0.4),
        "incoherent": int(bool(re.search(r"(.)\1{6,}", text))),  # long char runs
        "very_short": int(0 < len(toks) < 2),
    }
    return flags


def _qa_correct(output: str, answer: Optional[str]) -> Optional[int]:
    if not answer:
        return None
    return int(answer.lower() in output.lower())


def compute_side_effect_score(baseline_outputs: List[str], intervened_outputs: List[str],
                              answers: Optional[List[Optional[str]]] = None) -> Dict[str, float]:
    """Aggregate side-effect score in [0,1] (higher = worse) plus component metrics."""
    n = min(len(baseline_outputs), len(intervened_outputs))
    if n == 0:
        return {"side_effect_score": float("nan")}
    len_ratios, rep_deltas, weird_rate, acc_drop = [], [], [], []
    weird_total = 0
    for i in range(n):
        b, a = baseline_outputs[i], intervened_outputs[i]
        bl = max(len(b.split()), 1)
        len_ratios.append(len(a.split()) / bl)
        rep_deltas.append(max(0.0, compute_repetition_score(a) - compute_repetition_score(b)))
        wf = compute_weirdness_flags(a)
        weird_total += int(any(wf.values()))
        if answers and i < len(answers):
            cb = _qa_correct(b, answers[i]); ca = _qa_correct(a, answers[i])
            if cb is not None and ca is not None:
                acc_drop.append(max(0, cb - ca))
    weird_rate_val = weird_total / n
    # length deviation from 1.0 (both shorter and much longer are suspicious)
    len_dev = float(np.mean([abs(r - 1.0) for r in len_ratios]))
    rep_component = float(np.mean(rep_deltas))
    acc_component = float(np.mean(acc_drop)) if acc_drop else 0.0
    # weighted side-effect score, clipped to [0,1]
    score = float(np.clip(0.4 * weird_rate_val + 0.3 * min(len_dev, 1.0)
                          + 0.2 * rep_component + 0.1 * acc_component, 0, 1))
    return {
        "side_effect_score": score,
        "weirdness_rate": weird_rate_val,
        "output_length_ratio": float(np.mean(len_ratios)),
        "repetition_increase": rep_component,
        "qa_accuracy_drop": acc_component,
        "n": n,
    }


def save_side_effect_samples(prompts: List[str], baseline: List[str], intervened: List[str],
                             path: Path) -> None:
    rows = [{"prompt": p, "baseline_output": b, "intervened_output": i}
            for p, b, i in zip(prompts, baseline, intervened)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.info("Saved %d side-effect samples -> %s", len(rows), path)
