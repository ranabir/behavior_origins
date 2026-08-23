"""Comparing two behavioral subspaces.

New in this repo — the precursor had no equivalent. Phase 1 asks whether a subspace estimated from
one split/dataset/model is the *same object* as one estimated from another; Phase 2 asks how that
object moves across training stages. Both reduce to: given two orthonormal bases, how aligned are
the subspaces they span?

The primitive is **principal angles**. For orthonormal A [k, D] and B [m, D], the singular values
of A Bᵀ are cos θ₁ ≥ … ≥ cos θ_p (p = min(k, m)). θ₁ = 0 means the subspaces share a direction
exactly; θ_p = 90° means they are orthogonal in that direction.

Everything else here is a scalar summary of those angles. Which summary to report is a research
decision, recorded in docs/decisions/002_why_subspace_overlap_metric.md.

Interpretation warning: overlap is *not* comparable across dimensionalities without a baseline.
Two random k-dim subspaces of R^D already overlap by ≈ max(k,m)/D. Always report
`random_overlap_baseline` alongside a measured overlap — `overlap_report` does this for you.
"""
import logging
from typing import Dict, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def orthonormalize(V: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis with the same row space as V [k, D].

    Uses SVD (not Gram-Schmidt) so it is stable when rows are near-dependent. Rows that are
    numerically dependent are dropped, so the output may have fewer than k rows — callers that
    care should check `.shape[0]`.
    """
    V = np.asarray(V, dtype=np.float64)
    if V.ndim != 2:
        raise ValueError(f"expected a 2-D basis [k, D], got shape {V.shape}")
    if V.shape[0] == 0:
        raise ValueError("empty basis")
    U, s, Vt = np.linalg.svd(V, full_matrices=False)
    tol = max(V.shape) * np.finfo(float).eps * (s[0] if s.size else 0.0)
    keep = int((s > tol).sum())
    if keep < V.shape[0]:
        logger.warning("basis had %d dependent row(s); rank reduced %d -> %d",
                       V.shape[0] - keep, V.shape[0], keep)
    return Vt[:keep]


def principal_angles(A: np.ndarray, B: np.ndarray, assume_orthonormal: bool = False) -> np.ndarray:
    """Principal angles in radians between span(A) and span(B), ascending. Length min(k, m).

    Cosines are computed as the singular values of A Bᵀ and clipped into [0, 1] before arccos —
    without the clip, floating-point values a hair above 1 produce NaN for identical subspaces.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("bases must be 2-D [k, D]")
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"dimension mismatch: A is D={A.shape[1]}, B is D={B.shape[1]}")
    if not assume_orthonormal:
        A, B = orthonormalize(A), orthonormalize(B)
    s = np.linalg.svd(A @ B.T, compute_uv=False)
    return np.arccos(np.clip(s, 0.0, 1.0))


def principal_angles_deg(A: np.ndarray, B: np.ndarray, **kw) -> np.ndarray:
    return np.degrees(principal_angles(A, B, **kw))


def projection_overlap(A: np.ndarray, B: np.ndarray, assume_orthonormal: bool = False) -> float:
    """Normalized projection (chordal) overlap in [0, 1]:  ‖P_A P_B‖_F² / min(k, m) = mean cos²θ.

    1.0 iff the smaller subspace is contained in the larger; 0.0 iff they are orthogonal.
    This is the headline overlap metric for this project.
    """
    theta = principal_angles(A, B, assume_orthonormal=assume_orthonormal)
    if theta.size == 0:
        return float("nan")
    return float(np.mean(np.cos(theta) ** 2))


def chordal_distance(A: np.ndarray, B: np.ndarray, **kw) -> float:
    """sqrt(Σ sin²θ) — a metric on the Grassmannian. 0 = identical subspaces."""
    theta = principal_angles(A, B, **kw)
    return float(np.sqrt(np.sum(np.sin(theta) ** 2)))


def grassmann_distance(A: np.ndarray, B: np.ndarray, **kw) -> float:
    """sqrt(Σ θ²) — the geodesic distance on the Grassmannian, in radians."""
    theta = principal_angles(A, B, **kw)
    return float(np.sqrt(np.sum(theta ** 2)))


def random_overlap_baseline(k: int, m: int, d_model: int) -> float:
    """Expected `projection_overlap` for two independent uniformly-random subspaces.

    E‖P_A P_B‖_F² = k·m/D, so the min-normalized overlap is max(k, m)/D. This is the floor any
    measured overlap must clear. It rises with rank: a rank-8 "overlap" of 0.10 in a 2048-dim
    model is barely above chance (8/2048 ≈ 0.004) — but in a 64-dim space it would be at chance.
    """
    if d_model <= 0:
        raise ValueError("d_model must be positive")
    return float(max(k, m) / d_model)


def overlap_report(A: np.ndarray, B: np.ndarray, label_a: str = "A",
                   label_b: str = "B") -> Dict[str, float]:
    """All summaries at once, with the random baseline — the row written to a results table."""
    A_o, B_o = orthonormalize(A), orthonormalize(B)
    theta = principal_angles(A_o, B_o, assume_orthonormal=True)
    d_model = A_o.shape[1]
    baseline = random_overlap_baseline(A_o.shape[0], B_o.shape[0], d_model)
    overlap = float(np.mean(np.cos(theta) ** 2))
    return {
        "subspace_a": label_a,
        "subspace_b": label_b,
        "rank_a": int(A_o.shape[0]),
        "rank_b": int(B_o.shape[0]),
        "d_model": int(d_model),
        "projection_overlap": overlap,
        "random_overlap_baseline": baseline,
        "overlap_over_baseline": float(overlap / baseline) if baseline > 0 else float("nan"),
        "chordal_distance": float(np.sqrt(np.sum(np.sin(theta) ** 2))),
        "grassmann_distance": float(np.sqrt(np.sum(theta ** 2))),
        "first_principal_angle_deg": float(np.degrees(theta[0])),
        "max_principal_angle_deg": float(np.degrees(theta[-1])),
        "mean_principal_angle_deg": float(np.degrees(theta.mean())),
    }


def overlap_vs_rank(build_a, build_b, ranks: Sequence[int], d_model: int) -> list:
    """Overlap at each rank, for two subspace *constructors* `build(rank) -> V[rank, D]`.

    Used for rank stability: if two independent estimates of the "same" subspace agree at rank 1-2
    but diverge at rank 5+, the low-rank part is the reproducible object and the tail is noise.
    """
    rows = []
    for r in ranks:
        A, B = build_a(r), build_b(r)
        rec = overlap_report(A, B, label_a=f"A@rank{r}", label_b=f"B@rank{r}")
        rec["rank"] = int(r)
        rows.append(rec)
    return rows


def effective_rank(spectrum: Sequence[float], threshold: float = 0.90) -> int:
    """Smallest number of dimensions whose cumulative relative energy reaches `threshold`.

    A compact summary of "how many dimensions does this behavior actually need". Note it depends
    on how many singular values were computed: a spectrum truncated at k=8 cannot report >8.
    """
    s = np.asarray(spectrum, dtype=float)
    if s.size == 0:
        return 0
    total = s.sum()
    if total <= 0:
        return 0
    cum = np.cumsum(s / total)
    return int(np.searchsorted(cum, threshold) + 1)
