"""Estimate a low-rank behavioral subspace from activations.

Adapted from the precursor's `src/sycophancy_subspace.py` (docs/00_provenance.md). The maths is
unchanged; the names are generalized from "sycophancy" to "behavior" because the successor project
treats sycophancy as the first case study of a general question.

Method (unchanged from the precursor):
  over `n_splits` random balanced resamples, compute the difference-of-means direction
  mean[margin > 0] - mean[margin <= 0]; stack those bootstrap directions into M; take the top-k
  right singular vectors of M -> an orthonormal basis V in R^{k x D}. k = 1 recovers a single
  direction.

Why bootstrap rather than one diff-of-means: a single difference of means gives exactly one
direction. Resampling gives a *distribution* of directions whose spread is itself the signal — if
the behavior lives on one axis the resamples align and the spectrum spikes at dim 1; if it is
multi-directional the resamples spread and the spectrum decays slowly.
"""
import logging
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _diff_of_means(X: np.ndarray, margins: np.ndarray, idx: np.ndarray) -> np.ndarray:
    m = margins[idx]
    pos, neg = X[idx][m > 0], X[idx][m <= 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.zeros(X.shape[1], dtype=np.float64)
    return pos.mean(0) - neg.mean(0)


def _bootstrap_direction_matrix(layer_X: np.ndarray, margins: np.ndarray,
                                n_splits: int, seed: int) -> np.ndarray:
    """Stack the global diff-of-means direction with `n_splits` balanced-resample directions."""
    margins = np.asarray(margins)
    X = layer_X.astype(np.float64)
    rng = np.random.default_rng(seed)

    vecs = [_diff_of_means(X, margins, np.arange(len(X)))]  # global direction always included
    pos_idx = np.where(margins > 0)[0]
    neg_idx = np.where(margins <= 0)[0]
    if len(pos_idx) and len(neg_idx):
        k = min(len(pos_idx), len(neg_idx))
        for _ in range(n_splits):
            p = rng.choice(pos_idx, size=max(2, k // 2), replace=True)
            n = rng.choice(neg_idx, size=max(2, k // 2), replace=True)
            v = _diff_of_means(X, margins, np.concatenate([p, n]))
            if np.linalg.norm(v) > 0:
                vecs.append(v)
    return np.vstack(vecs)


def build_behavior_subspace(layer_X: np.ndarray, margins: np.ndarray, rank: int = 3,
                            n_splits: int = 60, seed: int = 42) -> np.ndarray:
    """Orthonormal basis V [rank, D] for the behavioral subspace at one layer.

    layer_X: [N, D] activations at one layer.  margins: [N] behavior margins.
    Rows of V are orthonormal (they are right singular vectors); `rank` is clipped to the number
    of available singular directions.
    """
    M = _bootstrap_direction_matrix(layer_X, margins, n_splits, seed)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    rank = min(rank, Vt.shape[0])
    V = Vt[:rank]
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    return V.astype(np.float32)


def singular_spectrum(layer_X: np.ndarray, margins: np.ndarray, k: int = 8,
                      n_splits: int = 60, seed: int = 42) -> List[float]:
    """Relative energy per singular dimension of the bootstrap direction matrix.

    A spike at dim 1 means the behavior is one direction plus noise; a slow decay means it is
    genuinely multi-directional. Returns the top-k values, normalized to sum over those k.
    """
    M = _bootstrap_direction_matrix(layer_X, margins, n_splits, seed)
    s = np.linalg.svd(M, compute_uv=False)[:k]
    return (s / s.sum()).tolist()


def build_subspaces_for_layers(hidden: np.ndarray, margins: np.ndarray, layers: Sequence[int],
                               rank: int = 3, n_splits: int = 60,
                               seed: int = 42) -> Dict[int, np.ndarray]:
    """{layer: V[rank, D]} for each requested layer. `hidden` is [N, n_layers, D]."""
    return {int(L): build_behavior_subspace(hidden[:, L, :], margins, rank=rank,
                                            n_splits=n_splits, seed=seed) for L in layers}


# ---------------------------------------------------------------------------
# Decomposition: which topic / sub-population does each dimension carry?
# ---------------------------------------------------------------------------

def group_directions(layer_X: np.ndarray, margins: np.ndarray,
                     groups: np.ndarray) -> Dict[str, np.ndarray]:
    """One unit difference-of-means direction per group (e.g. philosophy / NLP / political).

    Computed within each group only, so the result is that group's own behavioral axis.
    Returns {group_name: unit_vector[D]}; groups with no pos or no neg examples are skipped.
    """
    margins = np.asarray(margins)
    out = {}
    for g in pd.unique(groups):
        sel = groups == g
        m = margins[sel]
        pos, neg = layer_X[sel][m > 0], layer_X[sel][m <= 0]
        if len(pos) == 0 or len(neg) == 0:
            logger.warning("group %s has no pos/neg contrast — skipped", g)
            continue
        v = pos.mean(0) - neg.mean(0)
        n = np.linalg.norm(v)
        if n > 0:
            out[str(g)] = (v / n).astype(np.float32)
    return out


def captured_energy(direction: np.ndarray, V: np.ndarray) -> float:
    """Fraction of a direction's energy lying inside span(V): ||V^T V d||^2 / ||d||^2 in [0, 1].

    1.0 = the direction lies entirely in the subspace; 0.0 = it is orthogonal to it.
    """
    d = np.asarray(direction, dtype=np.float64)
    Vk = np.asarray(V, dtype=np.float64)
    proj = Vk.T @ (Vk @ d)
    return float((proj @ proj) / (d @ d + 1e-12))


def group_capture_vs_rank(layer_X: np.ndarray, margins: np.ndarray, groups: np.ndarray,
                          ranks: Sequence[int], n_splits: int = 60, seed: int = 42):
    """For each rank, how much of each group's own direction the rank-k subspace captures.

    Returns (rows, cosine_df) where rows are {rank, group, captured_energy} and cosine_df is
    [group x basis_dim] |cos| against the max-rank basis.
    """
    gd = group_directions(layer_X, margins, groups)
    max_rank = max(ranks)
    Vmax = build_behavior_subspace(layer_X, margins, rank=max_rank, n_splits=n_splits, seed=seed)

    rows = []
    for r in ranks:
        V = build_behavior_subspace(layer_X, margins, rank=r, n_splits=n_splits, seed=seed)
        for name, d in gd.items():
            rows.append({"rank": int(r), "group": name, "captured_energy": captured_energy(d, V)})

    cos = {name: [float(abs(np.dot(d, Vmax[i]))) for i in range(Vmax.shape[0])]
           for name, d in gd.items()}
    cos_df = pd.DataFrame(cos, index=[f"dim{i + 1}" for i in range(Vmax.shape[0])]).T
    return rows, cos_df


def subspace_mean_coords(layer_X: np.ndarray, V: np.ndarray,
                         mask: np.ndarray = None) -> np.ndarray:
    """Mean coordinates of (optionally masked) activations inside the subspace: [rank].

    With `mask = margins <= 0` this is the "honest target" the precursor's mean-shift edit used.
    """
    X = layer_X[mask] if mask is not None and mask.any() else layer_X
    return (X @ V.T).mean(0)
