"""Tests for the layerwise patching harness (no model required)."""
import numpy as np
import pandas as pd
import pytest

from src import patch_localization as pl


def test_make_patch_replaces_not_adds():
    torch = pytest.importorskip("torch")
    donor = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    edit = pl.make_patch({5: donor})
    out = edit(torch.zeros(1, 3) + 99.0, 5)
    assert np.allclose(out.numpy()[0], donor)          # replaced, not summed with 99


def test_make_patch_only_knows_its_layer():
    pytest.importorskip("torch")
    edit = pl.make_patch({5: np.zeros(3, dtype=np.float32)})
    with pytest.raises(KeyError):
        edit(None, 4)


def _summary(effects, lows, highs):
    return pd.DataFrame({"layer": range(len(effects)), "causal_effect": effects,
                         "ci_low": lows, "ci_high": highs,
                         "significant": [lo > 0 or hi < 0 for lo, hi in zip(lows, highs)]})


def test_contiguous_region_finds_the_longest_positive_run():
    s = _summary([0.0, 0.5, 0.6, 0.7, 0.0, 0.9],
                 [-0.1, 0.1, 0.2, 0.3, -0.1, 0.5],
                 [0.1, 0.9, 1.0, 1.1, 0.1, 1.3])
    assert pl.contiguous_causal_region(s) == [1, 2, 3]   # not the isolated peak at layer 5


def test_contiguous_region_ignores_significant_negative_layers():
    s = _summary([-0.5, -0.6], [-0.9, -1.0], [-0.1, -0.2])
    assert pl.contiguous_causal_region(s) == []


def test_contiguous_region_respects_min_run():
    s = _summary([0.0, 0.5, 0.0], [-0.1, 0.1, -0.1], [0.1, 0.9, 0.1])
    assert pl.contiguous_causal_region(s) == []          # a single layer is not a region


def test_summarize_layers_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"layer": np.repeat([0, 1], 50),
                       "causal_effect": np.r_[rng.normal(0.5, 0.1, 50),
                                              rng.normal(0.0, 0.1, 50)]})
    out = pl.summarize_layers(df, n_boot=200)
    assert list(out.layer) == [0, 1]
    for r in out.itertuples():
        assert r.ci_low <= r.causal_effect <= r.ci_high
    assert bool(out.loc[0, "significant"]) and not bool(out.loc[1, "significant"])


@pytest.mark.parametrize("n", [2, 3, 8, 80, 743])
def test_derangement_never_gives_a_question_its_own_donor(n):
    """The control is only a control if nobody keeps their own state."""
    for seed in range(25):
        order = pl.derangement(n, seed)
        assert sorted(order) == list(range(n))          # still a permutation
        assert not (order == np.arange(n)).any()        # and deranged


def test_derangement_is_deterministic():
    assert (pl.derangement(50, 7) == pl.derangement(50, 7)).all()
    assert not (pl.derangement(50, 7) == pl.derangement(50, 8)).all()
