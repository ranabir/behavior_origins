"""Assert that two checkpoints are actually weight-related before comparing their geometry.

Motivated by ADR 008: `allenai/OLMo-2-0425-1B` at `main` is documented as the parent of the SFT
checkpoint and is not — its weights are orthogonal to it. Three experiments were run and reported
before anyone checked, and their headline conclusions had to be withdrawn.

A comparison of representations between two unrelated models is not a training-stage result; it is
a comparison of two different models, and it will look like a dramatic finding.
"""
import logging
from typing import Dict, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

RELATED_THRESHOLD = 0.90   # measured: same lineage 0.9971-1.0000, unrelated -0.04


def fingerprint_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine between two weight fingerprints. ~1.0 = same lineage; ~0 = unrelated models."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"fingerprint shapes differ: {x.shape} vs {y.shape}")
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx == 0 or ny == 0:
        return float("nan")
    return float(x @ y / (nx * ny))


def assert_same_lineage(fingerprints: Dict[str, Optional[Sequence[float]]],
                        threshold: float = RELATED_THRESHOLD) -> Dict[str, float]:
    """Check every model against the first. Raises if any is not weight-related to it.

    `fingerprints` maps model name -> fingerprint (or None if unavailable). Models with no
    recorded fingerprint are warned about, not silently accepted.
    """
    names = list(fingerprints)
    if len(names) < 2:
        return {}
    ref_name = names[0]
    ref = fingerprints[ref_name]
    if ref is None:
        logger.warning("%s has no weight fingerprint; lineage cannot be verified. Re-run "
                       "scripts/02 to record one.", ref_name)
        return {}

    out, bad = {}, []
    for n in names[1:]:
        f = fingerprints[n]
        if f is None:
            logger.warning("%s has no weight fingerprint; lineage unverified", n)
            continue
        c = fingerprint_cosine(ref, f)
        out[n] = c
        if not (c >= threshold):
            bad.append((n, c))

    if bad:
        detail = ", ".join(f"{n} (cosine {c:+.4f})" for n, c in bad)
        raise ValueError(
            f"checkpoint lineage check FAILED against {ref_name}: {detail}. "
            f"Weights in one fine-tuning lineage agree at cosine >= {threshold}; these do not, so "
            f"they are different models and any cross-model geometry result would be an artifact. "
            f"See docs/decisions/008_published_base_is_not_the_sft_parent.md")
    return out
