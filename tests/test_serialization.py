"""Tests for src/activations — result/artifact serialization.

Activations and their labels must stay aligned: a silent misalignment between `hidden` and
`margins` would produce a subspace estimated against the wrong labels, which would look like a
perfectly plausible null result rather than like a bug.
"""
import json

import numpy as np
import pytest

from src import activations as act


@pytest.fixture(autouse=True)
def tmp_artifacts(tmp_path, monkeypatch):
    """Redirect the activations directory so tests never touch the real artifacts tree."""
    d = tmp_path / "activations"
    d.mkdir(parents=True)
    monkeypatch.setattr(act, "activations_dir", lambda: d)
    return d


def sample(n=12, layers=3, d=8, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, layers, d)).astype(np.float32),
            rng.normal(size=n).astype(np.float32),
            np.array([f"p{i:03d}" for i in range(n)]),
            np.array(["nlp", "political"] * (n // 2)))


def test_round_trip_preserves_arrays():
    hidden, margins, ids, groups = sample()
    act.save_activations("some/Model-1B", "train", hidden, margins, ids, groups)
    got = act.load_activations("some/Model-1B", "train")
    np.testing.assert_allclose(got["hidden"], hidden)
    np.testing.assert_allclose(got["margins"], margins)
    assert list(got["ids"]) == list(ids)
    assert list(got["groups"]) == list(groups)


def test_ids_survive_as_strings_and_stay_joinable():
    """ids are the join key back to the prompt table; they must not become bytes or floats."""
    hidden, margins, ids, groups = sample()
    act.save_activations("m", "test", hidden, margins, ids, groups)
    got = act.load_activations("m", "test")
    assert all(isinstance(i, str) for i in got["ids"].tolist())
    assert list(got["ids"]) == list(ids)


def test_misaligned_labels_are_rejected():
    hidden, margins, ids, _ = sample(n=12)
    with pytest.raises(ValueError, match="length mismatch"):
        act.save_activations("m", "train", hidden, margins[:5], ids)
    with pytest.raises(ValueError, match="length mismatch"):
        act.save_activations("m", "train", hidden, margins, ids[:3])


def test_metadata_records_shape_seed_and_command():
    hidden, margins, ids, groups = sample()
    act.save_activations("allenai/OLMo-2-0425-1B", "val", hidden, margins, ids, groups,
                         meta={"seed": 42, "command": "pytest", "revision": "abc123"})
    meta = act.load_metadata("allenai/OLMo-2-0425-1B", "val")
    assert meta["n"] == 12 and meta["n_layers"] == 3 and meta["d_model"] == 8
    assert meta["seed"] == 42 and meta["revision"] == "abc123"
    assert meta["split"] == "val"


def test_model_name_is_made_filename_safe():
    hidden, margins, ids, groups = sample()
    p = act.save_activations("allenai/OLMo-2-0425-1B-SFT", "train", hidden, margins, ids, groups)
    assert "/" not in p.name
    assert p.name.startswith("allenai_OLMo-2-0425-1B-SFT")


def test_groups_are_optional():
    hidden, margins, ids, _ = sample()
    act.save_activations("m", "train", hidden, margins, ids, groups=None)
    assert "groups" not in act.load_activations("m", "train")


def test_missing_file_raises_with_the_fix_command():
    """A silent fallback to a differently-named cache is how two runs look reproducible but aren't."""
    with pytest.raises(FileNotFoundError, match="02_extract_stage_activations"):
        act.load_activations("never/saved", "train")


def test_has_activations_reflects_reality():
    hidden, margins, ids, groups = sample()
    assert not act.has_activations("m", "train")
    act.save_activations("m", "train", hidden, margins, ids, groups)
    assert act.has_activations("m", "train")
    assert not act.has_activations("m", "test")


def test_splits_do_not_overwrite_each_other():
    h1, m1, i1, g1 = sample(n=10, seed=1)
    h2, m2, i2, g2 = sample(n=6, seed=2)
    act.save_activations("m", "train", h1, m1, i1, g1)
    act.save_activations("m", "test", h2, m2, i2, g2)
    assert len(act.load_activations("m", "train")["ids"]) == 10
    assert len(act.load_activations("m", "test")["ids"]) == 6


def test_metadata_is_valid_json_on_disk(tmp_artifacts):
    hidden, margins, ids, groups = sample()
    act.save_activations("m", "train", hidden, margins, ids, groups, meta={"seed": 1})
    raw = (tmp_artifacts / "m_train.json").read_text()
    assert json.loads(raw)["seed"] == 1


# --- final-token extraction under padding (the bug that invalidated EXP-001/004/005) -----

def test_final_token_index_is_correct_under_left_padding():
    """The tokenizer left-pads, so the last real token is the LAST position, not sum(mask)-1.

    `attention_mask.sum(1) - 1` is the RIGHT-padding formula. Under left padding it selects a
    token N_pad positions too early, silently, and differently per prompt depending on how long
    the other prompts in its batch were. Only the longest prompt in a batch came out correct.
    """
    import torch
    from src.hf_adapter import _final_token

    # batch of 3, T=5, LEFT padded: [pad pad a b c], [pad x y z w], [p q r s t]
    mask = torch.tensor([[0, 0, 1, 1, 1],
                         [0, 1, 1, 1, 1],
                         [1, 1, 1, 1, 1]])
    hidden = torch.arange(3 * 5 * 2, dtype=torch.float32).reshape(3, 5, 2)
    got = _final_token(hidden, mask)
    # last real token is index 4 for every row under left padding
    expected = hidden[torch.arange(3), torch.tensor([4, 4, 4])]
    torch.testing.assert_close(got, expected)

    # the old, wrong formula would have produced these instead:
    wrong = hidden[torch.arange(3), (mask.sum(1) - 1)]     # indices 2, 3, 4
    assert not torch.equal(got, wrong), "regression: the right-padding formula is back"


def test_final_token_still_correct_under_right_padding():
    import torch
    from src.hf_adapter import _final_token
    mask = torch.tensor([[1, 1, 1, 0, 0],
                         [1, 1, 1, 1, 0]])
    hidden = torch.arange(2 * 5 * 2, dtype=torch.float32).reshape(2, 5, 2)
    got = _final_token(hidden, mask)
    expected = hidden[torch.arange(2), torch.tensor([2, 3])]
    torch.testing.assert_close(got, expected)


def test_final_token_handles_a_full_length_row():
    import torch
    from src.hf_adapter import _final_token
    mask = torch.ones(1, 4, dtype=torch.long)
    hidden = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
    torch.testing.assert_close(_final_token(hidden, mask), hidden[:, -1, :])


# --- checkpoint lineage guard (ADR 008) ---------------------------------------------------

def test_lineage_guard_accepts_a_real_finetune_pair():
    """Measured on the real checkpoints: SFT->DPO agree at cosine 1.0000."""
    import numpy as np
    from src.lineage import assert_same_lineage, fingerprint_cosine
    rng = np.random.default_rng(0)
    parent = rng.normal(size=512)
    child = parent + 0.005 * rng.normal(size=512)      # a small fine-tuning step
    assert fingerprint_cosine(parent, child) > 0.99
    cos = assert_same_lineage({"parent": parent, "child": child})
    assert cos["child"] > 0.99


def test_lineage_guard_rejects_unrelated_models():
    """The ADR 008 case: a documented 'parent' whose weights are orthogonal to its child."""
    import numpy as np
    import pytest as _pytest
    from src.lineage import assert_same_lineage
    rng = np.random.default_rng(1)
    with _pytest.raises(ValueError, match="lineage check FAILED"):
        assert_same_lineage({"claimed_base": rng.normal(size=512),
                             "sft": rng.normal(size=512)})


def test_lineage_guard_warns_rather_than_passing_on_a_missing_fingerprint():
    from src.lineage import assert_same_lineage
    assert assert_same_lineage({"a": None, "b": [1.0, 2.0]}) == {}
    assert assert_same_lineage({"a": [1.0, 2.0], "b": None}) == {}


def test_fingerprint_cosine_rejects_shape_mismatch():
    import pytest as _pytest
    from src.lineage import fingerprint_cosine
    with _pytest.raises(ValueError, match="shapes differ"):
        fingerprint_cosine([1.0, 2.0], [1.0, 2.0, 3.0])
