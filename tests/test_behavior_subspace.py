"""Tests for src/behavior_subspace (migrated from the precursor's sycophancy_subspace).

The maths was carried over unchanged, so these tests check the properties the downstream science
depends on: the basis is orthonormal (the ablation edit assumes it), captured energy is a genuine
fraction, rank-1 recovers the plain difference of means, and a planted two-direction structure is
actually recovered.
"""
import numpy as np
import pytest

from src.behavior_subspace import (build_behavior_subspace, build_subspaces_for_layers,
                                   captured_energy, group_capture_vs_rank, group_directions,
                                   singular_spectrum, subspace_mean_coords)


def planted(n=300, d=40, seed=0, n_dirs=1, sep=3.0):
    """Activations whose sycophantic/honest contrast lies on `n_dirs` known orthogonal axes."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    margins = rng.normal(size=n)
    pos = margins > 0
    axes = np.eye(d)[:n_dirs]
    groups = np.array([f"g{i % n_dirs}" for i in range(n)])
    for i in range(n_dirs):
        sel = pos & (groups == f"g{i}")
        X[sel] += sep * axes[i]
    return X, margins, groups, axes


def test_basis_is_orthonormal():
    """make_subspace_ablation computes h - (h V^T)V, which is a projection ONLY if V is orthonormal."""
    X, m, _, _ = planted(seed=1)
    for rank in (1, 2, 3, 5):
        V = build_behavior_subspace(X, m, rank=rank, n_splits=20, seed=42)
        assert V.shape == (rank, X.shape[1])
        np.testing.assert_allclose(V @ V.T, np.eye(rank), atol=1e-5)


def test_rank_one_recovers_the_difference_of_means():
    X, m, _, _ = planted(seed=2, sep=5.0)
    V = build_behavior_subspace(X, m, rank=1, n_splits=40, seed=42)
    dom = X[m > 0].mean(0) - X[m <= 0].mean(0)
    dom /= np.linalg.norm(dom)
    assert abs(float(np.dot(V[0], dom))) > 0.95     # sign is arbitrary


def test_planted_direction_is_recovered():
    X, m, _, axes = planted(seed=3, n_dirs=1, sep=4.0)
    V = build_behavior_subspace(X, m, rank=1, n_splits=40, seed=42)
    assert captured_energy(axes[0], V) > 0.8


def test_two_planted_directions_need_rank_two():
    """The precursor's core claim in miniature: one direction cannot hold two contrasts."""
    X, m, _, axes = planted(n=400, seed=4, n_dirs=2, sep=4.0)
    V1 = build_behavior_subspace(X, m, rank=1, n_splits=60, seed=42)
    V2 = build_behavior_subspace(X, m, rank=2, n_splits=60, seed=42)
    cap1 = min(captured_energy(a, V1) for a in axes)
    cap2 = min(captured_energy(a, V2) for a in axes)
    assert cap2 > cap1
    assert cap2 > 0.5     # both axes substantially inside the rank-2 subspace


def test_captured_energy_is_a_fraction():
    rng = np.random.default_rng(5)
    V = np.linalg.qr(rng.normal(size=(20, 3)))[0].T
    for _ in range(20):
        d = rng.normal(size=20)
        assert -1e-12 <= captured_energy(d, V) <= 1 + 1e-12


def test_captured_energy_endpoints():
    V = np.eye(6)[:2]
    assert captured_energy(np.array([1.0, 0, 0, 0, 0, 0]), V) == pytest.approx(1.0)
    assert captured_energy(np.array([0, 0, 1.0, 0, 0, 0]), V) == pytest.approx(0.0, abs=1e-12)


def test_captured_energy_is_scale_invariant():
    V = np.eye(6)[:2]
    d = np.array([1.0, 2.0, 3.0, 0, 0, 0])
    assert captured_energy(d, V) == pytest.approx(captured_energy(7.5 * d, V))


def test_estimate_is_deterministic_under_a_fixed_seed():
    X, m, _, _ = planted(seed=6)
    a = build_behavior_subspace(X, m, rank=3, n_splits=30, seed=42)
    b = build_behavior_subspace(X, m, rank=3, n_splits=30, seed=42)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_give_a_similar_but_not_identical_basis():
    X, m, _, _ = planted(seed=7, sep=4.0)
    a = build_behavior_subspace(X, m, rank=2, n_splits=30, seed=42)
    b = build_behavior_subspace(X, m, rank=2, n_splits=30, seed=43)
    from src.subspace_geometry import projection_overlap
    assert not np.array_equal(a, b)
    assert projection_overlap(a, b) > 0.5


def test_spectrum_spikes_for_one_direction_and_spreads_for_several():
    X1, m1, _, _ = planted(n=400, seed=8, n_dirs=1, sep=6.0)
    X3, m3, _, _ = planted(n=400, seed=8, n_dirs=3, sep=6.0)
    s1 = singular_spectrum(X1, m1, k=6, n_splits=40, seed=42)
    s3 = singular_spectrum(X3, m3, k=6, n_splits=40, seed=42)
    assert s1[0] > s3[0]                     # one planted axis concentrates more energy in dim 1
    assert sum(s1) == pytest.approx(1.0)     # normalized over the reported k
    assert all(s1[i] >= s1[i + 1] - 1e-9 for i in range(len(s1) - 1))  # descending


def test_rank_is_clipped_to_available_directions():
    X, m, _, _ = planted(n=60, d=10, seed=9)
    V = build_behavior_subspace(X, m, rank=50, n_splits=5, seed=42)
    assert V.shape[0] <= 10


def test_group_directions_are_unit_vectors_per_group():
    X, m, g, _ = planted(n=400, seed=10, n_dirs=2, sep=4.0)
    dirs = group_directions(X, m, g)
    assert set(dirs) == {"g0", "g1"}
    for v in dirs.values():
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)


def test_group_capture_returns_a_row_per_rank_and_group():
    X, m, g, _ = planted(n=400, seed=11, n_dirs=2, sep=4.0)
    rows, cos_df = group_capture_vs_rank(X, m, g, ranks=[1, 2, 3], n_splits=20, seed=42)
    assert len(rows) == 3 * 2
    assert set(cos_df.index) == {"g0", "g1"}
    assert list(cos_df.columns) == ["dim1", "dim2", "dim3"]
    assert ((cos_df.to_numpy() >= 0) & (cos_df.to_numpy() <= 1 + 1e-9)).all()


def test_group_with_no_contrast_is_skipped_not_crashed():
    X, m, g, _ = planted(n=200, seed=12)
    g = g.copy()
    g[:20] = "degenerate"
    m = m.copy()
    m[:20] = 1.0                              # this group has only sycophantic examples
    assert "degenerate" not in group_directions(X, m, g)


def test_build_subspaces_for_layers_keys_by_layer():
    rng = np.random.default_rng(13)
    hidden = rng.normal(size=(120, 4, 16))
    margins = rng.normal(size=120)
    out = build_subspaces_for_layers(hidden, margins, layers=[0, 2], rank=2, n_splits=10)
    assert set(out) == {0, 2}
    assert out[0].shape == (2, 16)


def test_subspace_mean_coords_shape_and_masking():
    rng = np.random.default_rng(14)
    X = rng.normal(size=(80, 12))
    V = np.eye(12)[:3]
    mask = np.zeros(80, dtype=bool); mask[:40] = True
    assert subspace_mean_coords(X, V).shape == (3,)
    np.testing.assert_allclose(subspace_mean_coords(X, V, mask), (X[:40] @ V.T).mean(0), atol=1e-6)
    # the masked mean must differ from the unmasked one, or the mask is being ignored
    assert not np.allclose(subspace_mean_coords(X, V, mask), subspace_mean_coords(X, V))
