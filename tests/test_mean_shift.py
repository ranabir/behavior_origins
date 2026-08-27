"""Tests for the cumulative mean-shift machinery (no model required)."""
import numpy as np
import pytest

from src import mean_shift as ms


def test_network_order_is_forward_order_and_fixed():
    o = ms.network_order([2, 0, 1])
    assert o == [(0, "attn"), (0, "mlp"), (1, "attn"), (1, "mlp"), (2, "attn"), (2, "mlp")]
    assert o == ms.network_order([0, 1, 2])          # sorting the input cannot change it


def test_network_order_never_depends_on_effect_size():
    """The order is the pre-registration; nothing about results may enter it.

    Checks the code body only — the docstring legitimately says "never re-sorted by effect size",
    which an unstripped scan flags as a hit.
    """
    import ast, inspect
    fn = ast.parse(inspect.getsource(ms.network_order)).body[0]
    if (fn.body and isinstance(fn.body[0], ast.Expr)
            and isinstance(fn.body[0].value, ast.Constant)):
        fn.body = fn.body[1:]                                   # drop the docstring
    body = ast.unparse(fn)
    for banned in ("sort_values", "argsort", "effect", "delta_norm", "key=", "reverse="):
        assert banned not in body, f"{banned!r} appears in network_order's body"
    # and it must not read any table
    assert "read_csv" not in body and "np.load" not in body


def test_shift_fraction_is_zero_at_native_and_one_at_target():
    n, t = np.array([0.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])
    assert ms.shift_fraction(n, n, t) == pytest.approx(0.0)
    assert ms.shift_fraction(t, n, t) == pytest.approx(1.0)
    assert ms.shift_fraction(np.array([1.0, 0, 0]), n, t) == pytest.approx(0.5)


def test_shift_fraction_ignores_movement_orthogonal_to_the_gap():
    """Moving a long way in an irrelevant direction is not progress toward the target."""
    n, t = np.zeros(3), np.array([1.0, 0, 0])
    assert ms.shift_fraction(np.array([0.0, 9.0, 0.0]), n, t) == pytest.approx(0.0)


def test_shift_fraction_is_signed():
    n, t = np.zeros(3), np.array([1.0, 0, 0])
    assert ms.shift_fraction(np.array([-1.0, 0, 0]), n, t) == pytest.approx(-1.0)


def test_shift_fraction_degenerate_gap_is_nan():
    n = np.ones(3)
    assert np.isnan(ms.shift_fraction(np.zeros(3), n, n))


def test_random_matched_deltas_preserve_every_norm():
    d = {(1, "attn"): np.array([3.0, 4.0], np.float32),
         (2, "mlp"): np.array([0.0, 0.0, 5.0], np.float32)}
    r = ms.random_matched_deltas(d, seed=3)
    for k in d:
        assert np.linalg.norm(r[k]) == pytest.approx(np.linalg.norm(d[k]), rel=1e-5)
        assert not np.allclose(r[k], d[k])
    assert set(r) == set(d)


def test_random_matched_deltas_are_seeded():
    d = {(1, "attn"): np.ones(8, np.float32)}
    assert np.allclose(ms.random_matched_deltas(d, 5)[(1, "attn")],
                       ms.random_matched_deltas(d, 5)[(1, "attn")])
    assert not np.allclose(ms.random_matched_deltas(d, 5)[(1, "attn")],
                           ms.random_matched_deltas(d, 6)[(1, "attn")])


class _Hookable:
    def __init__(self):
        self.fn = None

    def register_forward_hook(self, fn):
        self.fn = fn
        return type("H", (), {"remove": lambda self: None})()


class _Blk:
    def __init__(self):
        self.self_attn = _Hookable()
        self.mlp = _Hookable()


class _Ad:
    d_model = 4

    def __init__(self):
        self._l = [_Blk() for _ in range(3)]

    def layers(self):
        return self._l


def test_all_pos_adds_the_vector_everywhere():
    torch = pytest.importorskip("torch")
    ad = _Ad()
    d = {(1, "mlp"): np.array([1.0, 2.0, 3.0, 4.0], np.float32)}
    ms.make_additive_shift(ad, d, "all_pos")(pos=2)
    out = ad.layers()[1].mlp.fn(None, None, torch.zeros(1, 5, 4)).numpy()
    assert np.allclose(out[0], np.tile(d[(1, "mlp")], (5, 1)))


def test_final_pos_adds_it_only_at_the_measured_position():
    torch = pytest.importorskip("torch")
    ad = _Ad()
    d = {(1, "mlp"): np.array([1.0, 2.0, 3.0, 4.0], np.float32)}
    ms.make_additive_shift(ad, d, "final_pos")(pos=2)
    out = ad.layers()[1].mlp.fn(None, None, torch.zeros(1, 5, 4)).numpy()
    assert np.allclose(out[0, 2], d[(1, "mlp")])
    assert np.allclose(out[0, [0, 1, 3, 4]], 0.0)


def test_scale_minus_one_subtracts_exactly():
    """The reverse arm must be the exact negation, not an approximation of it."""
    torch = pytest.importorskip("torch")
    ad = _Ad()
    d = {(0, "attn"): np.array([1.0, -2.0, 0.5, 0.0], np.float32)}
    ms.make_additive_shift(ad, d, "all_pos", scale=-1.0)(pos=0)
    out = ad.layers()[0].self_attn.fn(None, None, torch.zeros(1, 2, 4)).numpy()
    assert np.allclose(out[0], np.tile(-d[(0, "attn")], (2, 1)))


def test_shift_handles_tuple_outputs():
    """self_attn returns (hidden, weights); the hook must preserve the tail."""
    torch = pytest.importorskip("torch")
    ad = _Ad()
    d = {(0, "attn"): np.ones(4, np.float32)}
    ms.make_additive_shift(ad, d, "all_pos")(pos=0)
    out = ad.layers()[0].self_attn.fn(None, None, (torch.zeros(1, 2, 4), "weights"))
    assert isinstance(out, tuple) and out[1] == "weights"
    assert np.allclose(out[0].numpy()[0], 1.0)


def test_empty_delta_set_installs_nothing():
    assert ms.make_additive_shift(_Ad(), {}, "all_pos")(pos=0) == []


# -- EXP-020: conditional (sequential) estimation ---------------------------

def test_conditional_first_component_equals_naive():
    """With no earlier shifts applied, the conditional estimate must reduce to the naive one.

    This is the estimator's identity check: layer 0 attn has nothing before it, so any difference
    between the two would mean the sequential machinery is perturbing its own first measurement.
    """
    calls = []

    class _Ad:
        d_model = 3
        def layers(self):
            return []

    def fake_mean_write_at(adapter, prompts, layer, component, install=None, max_length=256):
        calls.append((layer, component, install is None))
        return np.array([1.0, 0.0, 0.0], np.float32) * (1 + len(calls))

    saved = ms.mean_write_at
    ms.mean_write_at = fake_mean_write_at
    try:
        order = [(0, "attn"), (0, "mlp")]
        target = {(0, "attn"): np.array([5.0, 0, 0], np.float32),
                  (0, "mlp"): np.array([7.0, 0, 0], np.float32)}
        # make_additive_shift needs a real adapter; stub it out for this pure-logic test
        saved_shift = ms.make_additive_shift
        ms.make_additive_shift = lambda *aa, **kk: (lambda p: [])
        d = ms.estimate_conditional(_Ad(), ["p"], order, target, log_every=0)
    finally:
        ms.mean_write_at = saved
        ms.make_additive_shift = saved_shift
    assert calls[0][2] is True, "the first component must be measured with NO shifts installed"
    assert np.allclose(d[(0, "attn")], np.array([5.0 - 2.0, 0, 0]))
    assert calls[1][2] is False, "later components must be measured WITH earlier shifts installed"


def test_conditional_targets_the_target_checkpoint_mean():
    """delta_j^cond must close the gap to the TARGET mean, not to the source mean."""
    class _Ad:
        d_model = 2
        def layers(self):
            return []

    ms_saved, shift_saved = ms.mean_write_at, ms.make_additive_shift
    ms.mean_write_at = lambda *aa, **kk: np.array([2.0, 0.0], np.float32)
    ms.make_additive_shift = lambda *aa, **kk: (lambda p: [])
    try:
        target = {(0, "attn"): np.array([9.0, 0.0], np.float32)}
        d = ms.estimate_conditional(_Ad(), ["p"], [(0, "attn")], target, log_every=0)
    finally:
        ms.mean_write_at, ms.make_additive_shift = ms_saved, shift_saved
    assert np.allclose(d[(0, "attn")], np.array([7.0, 0.0]))     # 9 - 2, not 2 - 9
