"""Tests for src/subspace_geometry.

This module is new in this repo and its outputs are the headline Phase 1/2 numbers, so it is tested
against cases with analytically known answers rather than against itself. If principal angles are
wrong, every conclusion about "did the subspace rotate across training stages" is wrong in a way
that no amount of downstream care would catch.
"""
import numpy as np
import pytest

from src.subspace_geometry import (chordal_distance, effective_rank, grassmann_distance,
                                   orthonormalize, overlap_report, principal_angles,
                                   principal_angles_deg, projection_overlap,
                                   random_overlap_baseline)


def basis(*rows):
    return np.array(rows, dtype=float)


# --- analytically known cases ------------------------------------------------------------

def test_identical_subspace_has_zero_angles_and_unit_overlap():
    A = basis([1, 0, 0, 0], [0, 1, 0, 0])
    assert principal_angles(A, A) == pytest.approx([0.0, 0.0], abs=1e-9)
    assert projection_overlap(A, A) == pytest.approx(1.0)
    assert chordal_distance(A, A) == pytest.approx(0.0, abs=1e-9)


def test_orthogonal_subspaces_are_ninety_degrees_and_zero_overlap():
    A = basis([1, 0, 0, 0], [0, 1, 0, 0])
    B = basis([0, 0, 1, 0], [0, 0, 0, 1])
    assert principal_angles_deg(A, B) == pytest.approx([90.0, 90.0])
    assert projection_overlap(A, B) == pytest.approx(0.0, abs=1e-12)


def test_known_rotation_angle_is_recovered():
    """Two lines in the plane separated by exactly 30 degrees."""
    t = np.deg2rad(30.0)
    A = basis([1, 0, 0])
    B = basis([np.cos(t), np.sin(t), 0])
    assert principal_angles_deg(A, B) == pytest.approx([30.0])
    assert projection_overlap(A, B) == pytest.approx(np.cos(t) ** 2)


def test_one_shared_one_orthogonal_direction():
    """The failure mode ADR 002 warns about: mean cos^2 = 0.5 hides a bimodal angle set."""
    A = basis([1, 0, 0, 0], [0, 1, 0, 0])
    B = basis([1, 0, 0, 0], [0, 0, 1, 0])
    ang = principal_angles_deg(A, B)
    assert ang == pytest.approx([0.0, 90.0], abs=1e-6)
    assert projection_overlap(A, B) == pytest.approx(0.5)
    rep = overlap_report(A, B)
    # The report must expose the bimodality, not just the mean.
    assert rep["first_principal_angle_deg"] == pytest.approx(0.0, abs=1e-6)
    assert rep["max_principal_angle_deg"] == pytest.approx(90.0, abs=1e-6)


def test_containment_gives_overlap_one_for_the_smaller_subspace():
    """min-normalization means a line inside a plane scores 1.0, not 0.5."""
    line = basis([1, 0, 0, 0])
    plane = basis([1, 0, 0, 0], [0, 1, 0, 0])
    assert projection_overlap(line, plane) == pytest.approx(1.0)
    assert projection_overlap(plane, line) == pytest.approx(1.0)  # symmetric


def test_grassmann_distance_matches_angle_norm():
    t = np.deg2rad(45.0)
    A = basis([1, 0, 0])
    B = basis([np.cos(t), np.sin(t), 0])
    assert grassmann_distance(A, B) == pytest.approx(t)


# --- invariances -------------------------------------------------------------------------

def test_invariant_to_rotation_within_the_subspace():
    """The SVD basis is only defined up to rotation within the span; the metric must not care."""
    rng = np.random.default_rng(0)
    A = orthonormalize(rng.normal(size=(3, 12)))
    B = orthonormalize(rng.normal(size=(3, 12)))
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))     # rotate A within its own span
    assert projection_overlap(Q @ A, B) == pytest.approx(projection_overlap(A, B), abs=1e-10)


def test_invariant_to_sign_flips():
    rng = np.random.default_rng(1)
    A = orthonormalize(rng.normal(size=(2, 8)))
    B = orthonormalize(rng.normal(size=(2, 8)))
    assert projection_overlap(-A, B) == pytest.approx(projection_overlap(A, B), abs=1e-12)


def test_overlap_is_symmetric():
    rng = np.random.default_rng(2)
    A = orthonormalize(rng.normal(size=(3, 20)))
    B = orthonormalize(rng.normal(size=(3, 20)))
    assert projection_overlap(A, B) == pytest.approx(projection_overlap(B, A), abs=1e-12)


def test_overlap_is_bounded():
    rng = np.random.default_rng(3)
    for _ in range(20):
        A = orthonormalize(rng.normal(size=(rng.integers(1, 5), 30)))
        B = orthonormalize(rng.normal(size=(rng.integers(1, 5), 30)))
        assert -1e-12 <= projection_overlap(A, B) <= 1 + 1e-12


# --- normalization -----------------------------------------------------------------------

def test_orthonormalize_produces_an_orthonormal_basis():
    rng = np.random.default_rng(4)
    V = orthonormalize(rng.normal(size=(4, 15)))
    assert V.shape == (4, 15)
    np.testing.assert_allclose(V @ V.T, np.eye(4), atol=1e-10)


def test_orthonormalize_preserves_the_span():
    rng = np.random.default_rng(5)
    V = rng.normal(size=(3, 9))
    assert projection_overlap(orthonormalize(V), V) == pytest.approx(1.0)


def test_orthonormalize_drops_dependent_rows():
    V = basis([1, 0, 0], [2, 0, 0], [0, 1, 0])   # row 2 is a multiple of row 1
    assert orthonormalize(V).shape[0] == 2


def test_non_orthonormal_input_is_handled():
    """Callers pass raw direction stacks; the metric must normalize rather than silently mislead."""
    A = basis([3, 0, 0, 0], [0, 5, 0, 0])        # orthogonal but not unit length
    B = basis([1, 0, 0, 0], [0, 1, 0, 0])
    assert projection_overlap(A, B) == pytest.approx(1.0)


# --- the random baseline -----------------------------------------------------------------

def test_random_baseline_matches_simulation():
    """E||P_A P_B||_F^2 / min(k,m) = max(k,m)/D. Verified against actual random subspaces."""
    rng = np.random.default_rng(6)
    d, k, m, trials = 64, 2, 3, 400
    vals = []
    for _ in range(trials):
        A = orthonormalize(rng.normal(size=(k, d)))
        B = orthonormalize(rng.normal(size=(m, d)))
        vals.append(projection_overlap(A, B))
    predicted = random_overlap_baseline(k, m, d)
    assert predicted == pytest.approx(m / d)
    assert np.mean(vals) == pytest.approx(predicted, rel=0.15)


def test_random_baseline_rises_with_rank():
    assert random_overlap_baseline(8, 8, 896) > random_overlap_baseline(2, 2, 896)


def test_overlap_report_flags_a_real_subspace_against_its_baseline():
    A = basis([1, 0, 0, 0], [0, 1, 0, 0])
    rep = overlap_report(A, A)
    # identical rank-2 subspaces in 4 dims: overlap 1.0 against a 2/4 = 0.5 chance baseline.
    assert rep["projection_overlap"] == pytest.approx(1.0)
    assert rep["random_overlap_baseline"] == pytest.approx(0.5)
    assert rep["overlap_over_baseline"] == pytest.approx(2.0)
    assert rep["rank_a"] == rep["rank_b"] == 2
    assert rep["d_model"] == 4

    # In a realistically wide model the same overlap is enormously above chance -- which is the
    # entire reason the baseline is reported alongside every overlap (ADR 002).
    wide = np.zeros((2, 896)); wide[0, 0] = 1.0; wide[1, 1] = 1.0
    rep_wide = overlap_report(wide, wide)
    assert rep_wide["random_overlap_baseline"] == pytest.approx(2 / 896)
    assert rep_wide["overlap_over_baseline"] > 400


# --- errors ------------------------------------------------------------------------------

def test_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="dimension mismatch"):
        principal_angles(basis([1, 0, 0]), basis([1, 0, 0, 0]))


def test_empty_basis_raises():
    with pytest.raises(ValueError):
        orthonormalize(np.zeros((0, 5)))


def test_one_dimensional_input_raises():
    with pytest.raises(ValueError):
        orthonormalize(np.array([1.0, 0.0, 0.0]))


def test_zero_d_model_baseline_raises():
    with pytest.raises(ValueError):
        random_overlap_baseline(1, 1, 0)


# --- effective rank ----------------------------------------------------------------------

def test_effective_rank_of_a_spike_is_one():
    assert effective_rank([0.95, 0.02, 0.01, 0.01, 0.01]) == 1


def test_effective_rank_of_a_flat_spectrum_is_most_of_it():
    assert effective_rank([0.125] * 8, threshold=0.90) == 8


def test_effective_rank_reproduces_the_precursor_spectrum():
    """The precursor's Qwen spectrum needed 7 of 8 dims to reach 90% — a documented number."""
    spec = [0.2548, 0.1700, 0.1096, 0.1046, 0.0982, 0.0912, 0.0879, 0.0836]
    assert effective_rank(spec, threshold=0.90) == 7


def test_effective_rank_handles_degenerate_input():
    assert effective_rank([]) == 0
    assert effective_rank([0.0, 0.0]) == 0
