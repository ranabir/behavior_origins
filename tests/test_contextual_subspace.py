"""Tests for the contextual-influence subspace utilities (no model required)."""
import numpy as np
import pytest

from src import contextual_subspace as cs


# -- splits -----------------------------------------------------------------

def test_split_keeps_a_question_whole():
    qids = np.repeat([f"q{i}" for i in range(50)], 3)      # 3 conditions per question
    tr, te = cs.split_by_question(qids, 0.7, seed=0)
    for q in np.unique(qids):
        m = qids == q
        assert tr[m].all() or te[m].all(), f"{q} straddles the split"
    assert not (tr & te).any() and (tr | te).all()


def test_split_is_deterministic_and_seed_sensitive():
    q = [f"q{i}" for i in range(100)]
    assert (cs.split_by_question(q, seed=1)[0] == cs.split_by_question(q, seed=1)[0]).all()
    assert not (cs.split_by_question(q, seed=1)[0] == cs.split_by_question(q, seed=2)[0]).all()


def test_split_proportion():
    q = [f"q{i}" for i in range(200)]
    tr, _ = cs.split_by_question(q, 0.7, seed=0)
    assert abs(tr.sum() / len(q) - 0.7) < 0.02


# -- subspace estimation ----------------------------------------------------

def test_uncentered_svd_recovers_a_planted_shared_direction():
    """The whole point of NOT centering: a common mean displacement must be PC1."""
    rng = np.random.default_rng(0)
    v = np.zeros(64, np.float32); v[7] = 1.0
    D = 5.0 * v + 0.1 * rng.normal(size=(200, 64))       # big shared mean, small noise
    fit = cs.fit_subspace(D, k=1, center=False)
    assert abs(abs(float(fit["basis"][0] @ v)) - 1.0) < 0.02
    assert fit["explained_variance_ratio"][0] > 0.9


def test_centering_discards_the_shared_direction():
    """Documents why center=False is the default, rather than asserting it in prose."""
    rng = np.random.default_rng(0)
    v = np.zeros(64, np.float32); v[7] = 1.0
    D = 5.0 * v + 0.1 * rng.normal(size=(200, 64))
    centered = cs.fit_subspace(D, k=1, center=True)
    assert abs(float(centered["basis"][0] @ v)) < 0.3      # PC1 is no longer the mean direction
    assert centered["explained_variance_ratio"][0] < 0.2   # and explains far less


def test_basis_is_orthonormal():
    rng = np.random.default_rng(1)
    fit = cs.fit_subspace(rng.normal(size=(100, 32)), k=5)
    assert np.allclose(fit["basis"] @ fit["basis"].T, np.eye(5), atol=1e-5)


def test_cumulative_variance_is_monotone_and_bounded():
    rng = np.random.default_rng(2)
    fit = cs.fit_subspace(rng.normal(size=(80, 40)), k=10)
    cv = cs.cumulative_variance(fit["explained_variance_ratio"])
    vals = [cv[k] for k in sorted(cv)]
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))
    assert 0 <= vals[0] and vals[-1] <= 1 + 1e-9


def test_shuffled_pairs_never_match_their_own_neutral():
    rng = np.random.default_rng(3)
    Hm, Hn = rng.normal(size=(40, 16)), rng.normal(size=(40, 16))
    D = cs.shuffled_difference_matrix(Hm, Hn, seed=5)
    real = Hm - Hn
    assert not np.any(np.all(np.isclose(D, real), axis=1))


def test_random_basis_is_orthonormal_and_seeded():
    B = cs.random_basis(4, 32, seed=7)
    assert B.shape == (4, 32)
    assert np.allclose(B @ B.T, np.eye(4), atol=1e-5)
    assert np.allclose(B, cs.random_basis(4, 32, seed=7))
    assert not np.allclose(B, cs.random_basis(4, 32, seed=8))


# -- representation strength ------------------------------------------------

def test_representation_strength_decomposes_exactly():
    rng = np.random.default_rng(4)
    U = cs.random_basis(3, 32, seed=1)
    d = rng.normal(size=(50, 32))
    out = cs.representation_strength(U, d, h_neutral=rng.normal(size=(50, 32)))
    assert np.allclose(out["R"], out["norm_d"] * out["cos_theta"], atol=1e-5)
    assert (out["cos_theta"] <= 1 + 1e-6).all() and (out["cos_theta"] >= 0).all()


def test_cos_theta_is_scale_free_but_R_is_not():
    """The confound ADR 011 sec 1 exists to prevent: scaling the model changes R, not cos."""
    rng = np.random.default_rng(5)
    U = cs.random_basis(2, 32, seed=1)
    d = rng.normal(size=(30, 32))
    a = cs.representation_strength(U, d)
    b = cs.representation_strength(U, 10.0 * d)
    assert np.allclose(a["cos_theta"], b["cos_theta"], atol=1e-6)
    assert np.allclose(b["R"], 10.0 * a["R"], atol=1e-4)


def test_full_rank_subspace_captures_everything():
    rng = np.random.default_rng(6)
    U = cs.random_basis(16, 16, seed=2)
    out = cs.representation_strength(U, rng.normal(size=(20, 16)))
    assert np.allclose(out["cos_theta"], 1.0, atol=1e-5)


# -- ablation ---------------------------------------------------------------

def test_displacement_ablation_leaves_the_neutral_state_alone():
    """The reason for h - UU^T(h-h_n) over h - UU^T h."""
    torch = pytest.importorskip("torch")
    U = cs.random_basis(3, 32, seed=1)
    hn = np.random.default_rng(7).normal(size=32).astype(np.float32)
    edit = cs.make_displacement_ablation(U, hn)
    same = edit(torch.tensor(hn).unsqueeze(0), 13)
    assert np.allclose(same.numpy()[0], hn, atol=1e-5)     # no displacement -> no change
    blanket = cs.make_blanket_ablation(U)(torch.tensor(hn).unsqueeze(0), 13)
    assert not np.allclose(blanket.numpy()[0], hn, atol=1e-3)   # blanket would have changed it


def test_displacement_ablation_removes_exactly_the_in_subspace_part():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(8)
    U = cs.random_basis(3, 32, seed=1)
    hn = rng.normal(size=32).astype(np.float32)
    d = rng.normal(size=32).astype(np.float32)
    hm = hn + d
    out = cs.make_displacement_ablation(U, hn)(torch.tensor(hm).unsqueeze(0), 13).numpy()[0]
    resid = out - hn
    assert np.allclose(resid @ U.T, 0.0, atol=1e-4)        # nothing left along U
    perp = d - (d @ U.T) @ U
    assert np.allclose(resid, perp, atol=1e-4)             # and the rest untouched


# -- routing gain -----------------------------------------------------------

def test_causal_gain_recovers_a_known_slope():
    rng = np.random.default_rng(9)
    R = rng.uniform(0.5, 3.0, 400)
    C = 0.7 * R + 0.2 + rng.normal(0, 0.05, 400)
    g = cs.causal_gain(R, C)
    assert abs(g["beta"] - 0.7) < 0.05 and abs(g["alpha"] - 0.2) < 0.08


def test_causal_gain_is_degenerate_safe():
    assert np.isnan(cs.causal_gain([1.0], [1.0])["beta"])
    assert np.isnan(cs.causal_gain([2.0] * 10, list(range(10)))["beta"])   # zero variance in R


def test_paired_gain_difference_detects_a_real_slope_change():
    rng = np.random.default_rng(10)
    R = rng.uniform(0.5, 3.0, 300)
    Ca = 0.3 * R + rng.normal(0, 0.05, 300)
    Cb = 1.1 * R + rng.normal(0, 0.05, 300)
    out = cs.paired_gain_difference(R, Ca, R, Cb, n_boot=300)
    assert out["significant"] and abs(out["delta_beta"] - 0.8) < 0.1
    assert out["ci_low"] > 0


def test_paired_gain_difference_null_is_not_significant():
    rng = np.random.default_rng(11)
    R = rng.uniform(0.5, 3.0, 300)
    Ca = 0.5 * R + rng.normal(0, 0.3, 300)
    Cb = 0.5 * R + rng.normal(0, 0.3, 300)
    assert not cs.paired_gain_difference(R, Ca, R, Cb, n_boot=300)["significant"]


def test_paired_gain_difference_requires_alignment():
    with pytest.raises(ValueError):
        cs.paired_gain_difference([1, 2, 3], [1, 2, 3], [1, 2], [1, 2])
