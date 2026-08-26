"""Tests for the attention/MLP/head patching harness (no model required)."""
import numpy as np
import pytest

from src import component_patching as cp


class _FakeCfg:
    num_attention_heads = 16
    head_dim = None


class _FakeModel:
    config = _FakeCfg()


class _FakeBlock:
    def __init__(self):
        self.self_attn = type("A", (), {"o_proj": object()})()
        self.mlp = object()


class _FakeAdapter:
    d_model = 2048
    model = _FakeModel()

    def __init__(self, n=4):
        self._layers = [_FakeBlock() for _ in range(n)]

    def layers(self):
        return self._layers


def test_head_geometry():
    a = _FakeAdapter()
    assert cp.n_heads(a) == 16
    assert cp.head_dim(a) == 128            # 2048 / 16, since config.head_dim is None
    assert cp.n_heads(a) * cp.head_dim(a) == a.d_model


def test_head_dim_prefers_explicit_config():
    a = _FakeAdapter()
    a.model.config.head_dim = 64
    try:
        assert cp.head_dim(a) == 64
    finally:
        a.model.config.head_dim = None


def test_module_resolution():
    a = _FakeAdapter()
    assert cp._module(a, 1, "attn") is a.layers()[1].self_attn
    assert cp._module(a, 1, "mlp") is a.layers()[1].mlp
    assert cp._module(a, 1, "block") is a.layers()[1]


def test_unknown_component_raises():
    with pytest.raises(ValueError):
        cp._module(_FakeAdapter(), 0, "layernorm")


def test_components_tuple_is_the_documented_set():
    assert cp.COMPONENTS == ("attn", "mlp", "block")


def test_conventions_record_the_asymmetry():
    """The attn arm subsumes its downstream effect on the MLP; that must stay documented."""
    assert "asymmetry" in cp.CONVENTIONS
    assert "downstream" in cp.CONVENTIONS["asymmetry"]


def test_head_slicing_is_exact():
    """A head patch must touch its own 128 columns and no others."""
    torch = pytest.importorskip("torch")
    a = _FakeAdapter()
    hd, H = cp.head_dim(a), cp.n_heads(a)
    donor = np.arange(H * hd, dtype=np.float32).reshape(H, hd)
    captured = {}

    class _Proj:
        def register_forward_pre_hook(self, fn):
            captured["fn"] = fn
            return type("H", (), {"remove": lambda self: None})()
    a.layers()[2].self_attn.o_proj = _Proj()

    install = cp._installer_heads(a, 2, [5], donor)
    install(pos=3)
    x = torch.zeros(1, 7, H * hd)
    out = captured["fn"](None, (x,))[0].numpy()
    assert np.allclose(out[0, 3, 5 * hd:6 * hd], donor[5])       # head 5 written
    assert np.allclose(np.delete(out[0, 3], slice(5 * hd, 6 * hd)), 0.0)   # nothing else
    assert np.allclose(out[0, [0, 1, 2, 4, 5, 6]], 0.0)          # no other position


def test_head_ablation_zeroes_only_its_slice():
    torch = pytest.importorskip("torch")
    a = _FakeAdapter()
    hd, H = cp.head_dim(a), cp.n_heads(a)
    captured = {}

    class _Proj:
        def register_forward_pre_hook(self, fn):
            captured["fn"] = fn
            return type("H", (), {"remove": lambda self: None})()
    a.layers()[0].self_attn.o_proj = _Proj()

    cp._installer_head_ablation(a, 0, [2, 9])(pos=1)
    x = torch.ones(1, 4, H * hd)
    out = captured["fn"](None, (x,))[0].numpy()
    for h in (2, 9):
        assert np.allclose(out[0, 1, h * hd:(h + 1) * hd], 0.0)
    keep = [h for h in range(H) if h not in (2, 9)]
    for h in keep:
        assert np.allclose(out[0, 1, h * hd:(h + 1) * hd], 1.0)
    assert np.allclose(out[0, [0, 2, 3]], 1.0)                   # other positions untouched


def test_installer_with_no_vector_installs_nothing():
    """The clean baseline must go through the same function, installing zero hooks."""
    assert cp._installer_component(_FakeAdapter(), 0, "attn", None)(pos=0) == []
    assert cp._installer_heads(_FakeAdapter(), 0, [1], None)(pos=0) == []
    assert cp._installer_heads(_FakeAdapter(), 0, [], np.zeros((16, 128)))(pos=0) == []


def test_derangement_delegates_and_is_a_derangement():
    for seed in range(10):
        o = cp.derangement(30, seed)
        assert sorted(o) == list(range(30))
        assert not (o == np.arange(30)).any()
