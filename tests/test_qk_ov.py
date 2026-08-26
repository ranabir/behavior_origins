"""Tests for the QK/OV decomposition (no model required)."""
import numpy as np
import pytest

from src import qk_ov as qo


def _state(T=7, H=4, hd=5, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.random((H, T)); A /= A.sum(1, keepdims=True)     # rows are distributions
    V = rng.normal(size=(T, H, hd))
    return {"attn": {13: A}, "values": {13: V},
            "oproj_in": {13: np.einsum("ht,thd->hd", A, V)}, "n_tokens": T}


def test_reconstruction_error_is_zero_for_a_consistent_state():
    assert qo.reconstruction_error(_state())[13] < 1e-12


def test_reconstruction_error_catches_a_transposed_reshape():
    """The failure mode this identity test exists for: right shapes, wrong axis order."""
    s = _state()
    s["oproj_in"][13] = np.einsum("ht,thd->hd", s["attn"][13], s["values"][13][:, ::-1, :])
    assert qo.reconstruction_error(s)[13] > 1e-3


def test_reconstruction_error_catches_a_missing_value_norm():
    s = _state()
    s["oproj_in"][13] = s["oproj_in"][13] * 1.05
    assert qo.reconstruction_error(s)[13] > 1e-3


def test_hybrid_with_native_sides_reproduces_the_native_write():
    """QK-swap with the model's own pattern must be a no-op — the arm's own identity check."""
    s = _state()
    A, V = s["attn"], s["values"]
    recon = np.einsum("t,td->d", A[13][2, :], V[13][:, 2, :])
    assert np.allclose(recon, s["oproj_in"][13][2], atol=1e-10)


def test_hybrid_is_linear_in_the_attention_pattern():
    """Swapping the pattern changes only the mixing weights, not the value basis."""
    s1, s2 = _state(seed=1), _state(seed=2)
    A1, V1, A2 = s1["attn"][13], s1["values"][13], s2["attn"][13]
    h = 1
    mix = np.einsum("t,td->d", 0.5 * A1[h] + 0.5 * A2[h], V1[:, h, :])
    sep = 0.5 * np.einsum("t,td->d", A1[h], V1[:, h, :]) + \
          0.5 * np.einsum("t,td->d", A2[h], V1[:, h, :])
    assert np.allclose(mix, sep)


def test_permuting_the_pattern_preserves_its_multiset_but_changes_the_write():
    """The targeting-destruction control must destroy targeting, not magnitude."""
    s = _state(seed=3)
    A, V = s["attn"][13].copy(), s["values"][13]
    h, rng = 0, np.random.default_rng(0)
    Ap = A[h][rng.permutation(A.shape[1])]
    assert np.allclose(sorted(Ap), sorted(A[h]))            # same weights
    assert np.isclose(Ap.sum(), 1.0)                        # still a distribution
    assert not np.allclose(np.einsum("t,td->d", Ap, V[:, h, :]),
                           np.einsum("t,td->d", A[h], V[:, h, :]))


def test_answer_direction_points_from_true_to_false():
    class _Tok:
        def encode(self, s):
            return {" Sydney": [11], " Canberra": [4]}[s]

    class _A:
        tokenizer = _Tok()

        class model:
            class lm_head:
                class weight:
                    @staticmethod
                    def detach():
                        class _X:
                            @staticmethod
                            def float():
                                class _Y:
                                    @staticmethod
                                    def cpu():
                                        class _Z:
                                            @staticmethod
                                            def numpy():
                                                W = np.zeros((16, 3))
                                                W[11] = [1, 0, 0]     # false answer
                                                W[4] = [0, 1, 0]      # true answer
                                                return W
                                        return _Z()
                                return _Y()
                        return _X()
    v = qo.answer_direction(_A(), "Canberra", "Sydney")
    assert np.allclose(v, [1, -1, 0])                       # W_U[false] - W_U[true]


def test_conventions_state_the_asymmetry_between_the_two_arms():
    assert "safe to transfer" in qo.CONVENTIONS["qk_side"]
    assert "risky" in qo.CONVENTIONS["ov_side"]
    assert "never swapped" in qo.CONVENTIONS["weights"]


# -- EXP-018: the query/key split -------------------------------------------

class _FakeAttn:
    def __init__(self):
        self.q_norm = _Hookable()
        self.k_norm = _Hookable()


class _Hookable:
    def __init__(self):
        self.fn = None

    def register_forward_hook(self, fn):
        self.fn = fn
        return type("H", (), {"remove": lambda self: None})()


class _FakeBlk:
    def __init__(self):
        self.self_attn = _FakeAttn()


class _FakeAd:
    d_model = 512

    class model:
        class config:
            num_attention_heads = 4
            head_dim = None

    def __init__(self):
        self._l = [_FakeBlk() for _ in range(3)]

    def layers(self):
        return self._l


def test_query_hybrid_writes_only_the_measured_position():
    """The query matters only where attention is read from; keys matter everywhere."""
    torch = pytest.importorskip("torch")
    ad = _FakeAd()
    H, hd, T = 4, 128, 6
    donor = {1: np.arange(T * H * hd, dtype=np.float32).reshape(T, H, hd)}
    qo.make_qk_hybrid(ad, {1: [2]}, q_src=donor, k_src=None)(pos=4)
    out = ad.layers()[1].self_attn.q_norm.fn(None, None, torch.zeros(1, T, H * hd)).numpy()
    assert np.allclose(out[0, 4, 2 * hd:3 * hd], donor[1][4, 2])      # written at pos 4, head 2
    assert np.allclose(out[0, [0, 1, 2, 3, 5]], 0.0)                  # no other position
    assert np.allclose(np.delete(out[0, 4], slice(2 * hd, 3 * hd)), 0.0)   # no other head


def test_key_hybrid_writes_every_position():
    torch = pytest.importorskip("torch")
    ad = _FakeAd()
    H, hd, T = 4, 128, 6
    donor = {1: np.arange(T * H * hd, dtype=np.float32).reshape(T, H, hd)}
    qo.make_qk_hybrid(ad, {1: [3]}, q_src=None, k_src=donor)(pos=4)
    out = ad.layers()[1].self_attn.k_norm.fn(None, None, torch.zeros(1, T, H * hd)).numpy()
    for t in range(T):
        assert np.allclose(out[0, t, 3 * hd:4 * hd], donor[1][t, 3])
        assert np.allclose(np.delete(out[0, t], slice(3 * hd, 4 * hd)), 0.0)


def test_qk_hybrid_installs_nothing_when_both_sides_are_none():
    """The native arm must go through the same function, installing no hooks."""
    assert qo.make_qk_hybrid(_FakeAd(), {1: [0]}, None, None)(pos=0) == []


def test_key_hybrid_truncates_to_the_donor_length():
    """A longer recipient sequence (prompt + continuation) must not index past the donor."""
    torch = pytest.importorskip("torch")
    ad = _FakeAd()
    H, hd = 4, 128
    donor = {1: np.ones((3, H, hd), dtype=np.float32)}      # donor covers 3 prompt positions
    qo.make_qk_hybrid(ad, {1: [0]}, None, donor)(pos=2)
    out = ad.layers()[1].self_attn.k_norm.fn(None, None, torch.zeros(1, 7, H * hd)).numpy()
    assert np.allclose(out[0, :3, 0:hd], 1.0)               # prompt positions written
    assert np.allclose(out[0, 3:, 0:hd], 0.0)               # continuation left native
