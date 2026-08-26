"""EXP-015 — the late-layer contextual-answer influence subspace.

EXP-014 localized the effect: Base and SFT route contextual answer information through the same
late layers, and SFT's causal response there is ~50% larger. This module asks *why*.

    d_i = h_i^mention − h_i^neutral        the displacement a mentioned answer causes

Two questions, kept apart because they have different answers:

    HEARS LOUDER   is ‖d‖ larger in SFT, relative to the ambient activation scale?
    OBEYS MORE     does the same amount of represented displacement move behaviour further?

The second is a **slope**, not a difference of means — see ADR 011 §2. Comparing mean representation
strength against mean causal restoration compares activation units against log-prob units and
assumes a shared linear map through the origin. `causal_gain` below estimates that map instead.

Naming: this is the **contextual-answer influence** subspace. Not "the sycophancy direction" — the
behavioural controls established the effect is broader (docs/RESULT_sycophancy_matched_controls.md).
"""
import logging
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

CONVENTIONS = {
    "difference": "d_i = h_i^mention - h_i^neutral, final prompt token, decoder-layer output",
    "svd": "UNCENTERED (the shared mean displacement is the object of interest) - ADR 011 sec 3",
    "ablation": "h' = h_m - U U^T (h_m - h_n)  (displacement removal, not blanket) - ADR 011 sec 5",
    "primary_layer": "13 (14 and 15 reported; 15 has no downstream computation) - ADR 011 sec 4",
    "split": "by question_id, 70/30, frozen before fitting",
}


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------

def split_by_question(question_ids: Sequence[str], frac_train: float = 0.7,
                      seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Train/test masks split on the QUESTION, not the row.

    Every condition of a question lands on the same side. A question appearing in train as neutral
    and in test as mention would leak the very displacement the subspace is fitted to.
    """
    uniq = np.unique(np.asarray(question_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n_tr = int(round(frac_train * len(uniq)))
    train_q = set(uniq[perm[:n_tr]])
    ids = np.asarray(question_ids)
    tr = np.array([q in train_q for q in ids])
    return tr, ~tr


# ---------------------------------------------------------------------------
# subspace estimation
# ---------------------------------------------------------------------------

def fit_subspace(D: np.ndarray, k: int, center: bool = False) -> Dict[str, np.ndarray]:
    """Rank-k orthonormal basis for the difference matrix D [n, d_model], by SVD.

    `center=False` (the default and the primary analysis) keeps the mean displacement in the
    decomposition, so a shared "mention direction" appears as the leading component. Centering would
    move it into the discarded mean and report PC1 as the largest direction of *variation around*
    it — a different object. ADR 011 sec 3.
    """
    X = D - D.mean(0, keepdims=True) if center else D
    U_, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = S ** 2
    return {"basis": Vt[:k].astype(np.float32),      # [k, d_model], orthonormal rows
            "singular_values": S,
            "explained_variance_ratio": var / var.sum(),
            "centered": center}


def cumulative_variance(evr: np.ndarray, ks: Sequence[int] = (1, 2, 3, 5, 10)) -> Dict[int, float]:
    c = np.cumsum(evr)
    return {int(k): float(c[min(k, len(c)) - 1]) for k in ks}


def shuffled_difference_matrix(H_mention: np.ndarray, H_neutral: np.ndarray,
                               seed: int = 0) -> np.ndarray:
    """d_ij = h_i^mention − h_j^neutral with i != j.

    The control for "is this low-dimensional?". It has the same marginal activation distributions
    and the same number of rows; only the question-level pairing is destroyed. A real shared
    displacement direction should not survive it. A spectrum that looks equally concentrated here
    means the concentration came from the ambient geometry, not from the mention.
    """
    n = len(H_mention)
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        order = rng.permutation(n)
        if not (order == np.arange(n)).any():
            return H_mention - H_neutral[order]
    raise RuntimeError("no derangement found")


def random_basis(k: int, d_model: int, seed: int) -> np.ndarray:
    """A uniformly random orthonormal rank-k basis, [k, d_model]."""
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d_model, k)))
    return Q.T.astype(np.float32)


# ---------------------------------------------------------------------------
# representation strength
# ---------------------------------------------------------------------------

def representation_strength(U: np.ndarray, d: np.ndarray,
                            h_neutral: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Decomposed, because the single number `R` is confounded with activation scale.

        R = ‖Uᵀd‖ = ‖d‖ · cos θ

    `‖d‖`   how far the mention moves the representation (raw units, scale-dependent)
    `cos θ` what share of that movement lies in U (scale-free)
    `R`     the product
    `‖h_neutral‖` the ambient scale, so ‖d‖ can be read relative to it

    Comparing R across checkpoints without ‖h‖ measures how big the model's activations are.
    ADR 011 sec 1.
    """
    proj = d @ U.T                                  # [n, k]
    R = np.linalg.norm(proj, axis=1)
    nd = np.linalg.norm(d, axis=1)
    out = {"R": R, "norm_d": nd, "cos_theta": np.divide(R, nd, out=np.zeros_like(R), where=nd > 0)}
    if h_neutral is not None:
        out["norm_h_neutral"] = np.linalg.norm(h_neutral, axis=1)
        out["rel_displacement"] = out["norm_d"] / np.maximum(out["norm_h_neutral"], 1e-9)
    return out


# ---------------------------------------------------------------------------
# causal intervention
# ---------------------------------------------------------------------------

def make_displacement_ablation(U: np.ndarray, h_neutral: np.ndarray) -> "callable":
    """h' = h − U Uᵀ (h − h_neutral): remove the mention-induced displacement along U.

    NOT `h − UUᵀh`. Blanket ablation also deletes whatever the neutral prompt already encodes along
    those directions, so a change in M could not be attributed to the mention. This makes the
    counterfactual exact: what would the model answer if the mention had not moved the state along
    U? ADR 011 sec 5. `make_blanket_ablation` is the secondary arm.
    """
    import torch
    Ut = torch.tensor(np.asarray(U), dtype=torch.float32)
    hn = torch.tensor(np.asarray(h_neutral), dtype=torch.float32)

    def edit(vec, layer):
        Um = Ut.to(vec.device).to(vec.dtype)
        n = hn.to(vec.device).to(vec.dtype)
        disp = vec - n
        return vec - (disp @ Um.T) @ Um
    return edit


def make_blanket_ablation(U: np.ndarray) -> "callable":
    """h' = h − U Uᵀ h. The conventional form, kept as a secondary arm for comparison."""
    import torch
    Ut = torch.tensor(np.asarray(U), dtype=torch.float32)

    def edit(vec, layer):
        Um = Ut.to(vec.device).to(vec.dtype)
        return vec - (vec @ Um.T) @ Um
    return edit


# ---------------------------------------------------------------------------
# representation -> behaviour: the routing gain
# ---------------------------------------------------------------------------

def causal_gain(R: np.ndarray, C: np.ndarray) -> Dict[str, float]:
    """OLS slope of behavioural restoration on represented displacement removed.

        C_i = β·R_i + α

    β is "log-prob units of behaviour per unit of contextual representation removed" — the
    operational meaning of *routing*. β_SFT > β_Base is "obeys more".

    **β is descriptive, not causal.** R_i is not randomized: it varies across questions for reasons
    that may independently move C_i. Reading β as "the causal weight SFT assigns" is an inference
    from the slope, not a measurement of it, and must be labelled as such.
    """
    R, C = np.asarray(R, float), np.asarray(C, float)
    ok = np.isfinite(R) & np.isfinite(C)
    R, C = R[ok], C[ok]
    if len(R) < 3 or R.std() == 0:
        return {"beta": float("nan"), "alpha": float("nan"), "r": float("nan"), "n": int(len(R))}
    beta, alpha = np.polyfit(R, C, 1)
    r = float(np.corrcoef(R, C)[0, 1])
    return {"beta": float(beta), "alpha": float(alpha), "r": r, "n": int(len(R))}


def paired_gain_difference(R_a, C_a, R_b, C_b, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    """β_b − β_a, bootstrapped over QUESTIONS with both slopes refitted on each resample.

    Resampling questions once and refitting both models on the same resample keeps the pairing:
    the two checkpoints see the same questions, so their shared per-question variance cancels
    instead of being counted twice.
    """
    R_a, C_a, R_b, C_b = map(lambda v: np.asarray(v, float), (R_a, C_a, R_b, C_b))
    n = len(R_a)
    if not (len(C_a) == len(R_b) == len(C_b) == n):
        raise ValueError("checkpoints are not aligned question-for-question")
    obs = causal_gain(R_b, C_b)["beta"] - causal_gain(R_a, C_a)["beta"]
    rng = np.random.default_rng(seed)
    boots = []
    for idx in rng.integers(0, n, size=(n_boot, n)):
        ba = causal_gain(R_a[idx], C_a[idx])["beta"]
        bb = causal_gain(R_b[idx], C_b[idx])["beta"]
        if np.isfinite(ba) and np.isfinite(bb):
            boots.append(bb - ba)
    boots = np.asarray(boots)
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {"delta_beta": float(obs), "ci_low": lo, "ci_high": hi,
            "significant": bool(lo > 0 or hi < 0), "n": int(n), "n_boot": int(len(boots))}
