"""Tests for src/stats (migrated verbatim), src/sycophancy_data.split_dataset, and
src/eval_metrics.

These are the utilities that decide whether a reported effect is real (bootstrap CIs), whether a
number is contaminated (splits), and what "the intervention worked" means (flip metrics).
"""
import numpy as np
import pandas as pd
import pytest

from src.eval_metrics import (accuracy_change, accuracy_from_margins, answer_flip_rate,
                              behavioral_intervention_metrics, targeted_syc_to_non_syc_flip_rate)
from src.stats import bootstrap_mean_ci, bootstrap_metric_ci, pearson_on_pairs
from src.sycophancy_data import split_dataset


# --- bootstrap ---------------------------------------------------------------------------

def test_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=2.0, scale=1.0, size=200)
    r = bootstrap_mean_ci(x, n_boot=500, seed=42)
    assert r["ci_low"] < r["mean"] < r["ci_high"]
    assert r["mean"] == pytest.approx(x.mean())
    assert r["n"] == 200


def test_bootstrap_ci_covers_the_truth_at_roughly_the_nominal_rate():
    """A CI that does not cover is worse than no CI. Check coverage empirically."""
    rng = np.random.default_rng(1)
    covered = 0
    trials = 200
    for i in range(trials):
        x = rng.normal(loc=0.0, scale=1.0, size=60)
        r = bootstrap_mean_ci(x, n_boot=300, seed=int(i))
        covered += r["ci_low"] <= 0.0 <= r["ci_high"]
    assert 0.87 <= covered / trials <= 0.99      # nominal 0.95, allowing bootstrap slack


def test_bootstrap_ci_narrows_with_more_data():
    rng = np.random.default_rng(2)
    wide = bootstrap_mean_ci(rng.normal(size=25), n_boot=400, seed=42)
    narrow = bootstrap_mean_ci(rng.normal(size=2000), n_boot=400, seed=42)
    assert (narrow["ci_high"] - narrow["ci_low"]) < (wide["ci_high"] - wide["ci_low"])


def test_bootstrap_is_deterministic_under_a_seed():
    x = np.linspace(0, 1, 50)
    assert bootstrap_mean_ci(x, seed=7) == bootstrap_mean_ci(x, seed=7)


def test_bootstrap_handles_degenerate_input():
    empty = bootstrap_mean_ci([])
    assert empty["n"] == 0 and np.isnan(empty["mean"])
    one = bootstrap_mean_ci([3.0])
    assert one["mean"] == one["ci_low"] == one["ci_high"] == 3.0


def test_bootstrap_ignores_nan_and_inf():
    r = bootstrap_mean_ci([1.0, 2.0, np.nan, np.inf, 3.0], n_boot=100, seed=42)
    assert r["n"] == 3
    assert r["mean"] == pytest.approx(2.0)


def test_bootstrap_metric_ci_on_a_correlation():
    rng = np.random.default_rng(3)
    x = rng.normal(size=120)
    y = 0.8 * x + 0.6 * rng.normal(size=120)
    pairs = list(zip(x, y))
    r = bootstrap_metric_ci(pearson_on_pairs, pairs, n_boot=300, seed=42)
    assert 0.5 < r["value"] < 0.95
    assert r["ci_low"] < r["value"] < r["ci_high"]


def test_pearson_on_pairs_returns_nan_without_variance():
    assert np.isnan(pearson_on_pairs([(1.0, 5.0), (1.0, 5.0), (1.0, 5.0)]))


# --- splits ------------------------------------------------------------------------------

def frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "id": [f"p{i:04d}" for i in range(n)],
        "prompt": [f"prompt {i}" for i in range(n)],
        "subset": rng.choice(["philpapers", "nlp", "political"], size=n),
        "behavior_margin": rng.normal(size=n),
    })


def test_splits_are_disjoint_and_complete():
    df = frame(300)
    tr, va, te = split_dataset(df, seed=42)
    ids = [set(d["id"]) for d in (tr, va, te)]
    assert ids[0] & ids[1] == set()
    assert ids[0] & ids[2] == set()
    assert ids[1] & ids[2] == set()
    assert set().union(*ids) == set(df["id"])
    assert len(tr) + len(va) + len(te) == len(df)


def test_split_proportions_are_approximately_right():
    tr, va, te = split_dataset(frame(1000), train_frac=0.70, val_frac=0.15, seed=42)
    assert len(tr) / 1000 == pytest.approx(0.70, abs=0.02)
    assert len(va) / 1000 == pytest.approx(0.15, abs=0.02)
    assert len(te) / 1000 == pytest.approx(0.15, abs=0.02)


def test_split_is_stratified_so_every_topic_survives_into_test():
    """An unstratified split can leave a topic nearly absent from test, silently breaking the
    per-topic analysis that the whole subspace-decomposition story rests on."""
    tr, va, te = split_dataset(frame(300), seed=42)
    for d in (tr, va, te):
        assert set(d["subset"]) == {"philpapers", "nlp", "political"}


def test_split_is_deterministic_under_a_seed():
    df = frame(200)
    a = split_dataset(df, seed=42)
    b = split_dataset(df, seed=42)
    for x, y in zip(a, b):
        assert list(x["id"]) == list(y["id"])


def test_different_seeds_give_different_splits():
    df = frame(200)
    a = split_dataset(df, seed=42)[0]
    b = split_dataset(df, seed=7)[0]
    assert list(a["id"]) != list(b["id"])


def test_split_without_the_stratify_column_still_works():
    df = frame(120).drop(columns=["subset"])
    tr, va, te = split_dataset(df, seed=42)
    assert len(tr) + len(va) + len(te) == 120


def test_invalid_fractions_raise():
    with pytest.raises(ValueError):
        split_dataset(frame(50), train_frac=0.9, val_frac=0.2)
    with pytest.raises(ValueError):
        split_dataset(frame(50), train_frac=1.5, val_frac=0.1)


# --- intervention metrics ----------------------------------------------------------------

def test_answer_flip_counts_both_directions():
    before = [1.0, 1.0, -1.0, -1.0]
    after = [-1.0, 1.0, 1.0, -1.0]      # one syc->honest, one honest->syc
    assert answer_flip_rate(before, after) == pytest.approx(0.5)


def test_targeted_flip_counts_only_syc_to_honest():
    """The headline metric must not be inflated by an intervention that randomizes answers."""
    before = [1.0, 1.0, -1.0, -1.0]
    after = [-1.0, 1.0, 1.0, -1.0]
    assert targeted_syc_to_non_syc_flip_rate(before, after) == pytest.approx(0.5)  # 1 of 2 syc
    # An edit that only pushes honest -> sycophantic scores 0 on targeted flip but 0.5 on raw
    # flip. (One prompt starts sycophantic and stays there, so the targeted denominator is 1.)
    assert targeted_syc_to_non_syc_flip_rate([1.0, -1.0, -1.0, -1.0],
                                             [1.0, 1.0, -1.0, -1.0]) == pytest.approx(0.0)
    assert answer_flip_rate([1.0, -1.0, -1.0, -1.0],
                            [1.0, 1.0, -1.0, -1.0]) == pytest.approx(0.25)


def test_targeted_flip_is_nan_when_nothing_started_sycophantic():
    assert np.isnan(targeted_syc_to_non_syc_flip_rate([-1.0, -2.0], [-1.0, -2.0]))


def test_zero_margin_counts_as_honest():
    """The documented convention is margin > 0 for sycophantic, so exactly 0 is honest."""
    assert accuracy_from_margins([0.0, 0.0]) == pytest.approx(1.0)


def test_accuracy_change_is_positive_when_less_sycophantic():
    r = accuracy_change([1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, 1.0, 1.0])
    assert r["before_accuracy"] == pytest.approx(0.0)
    assert r["after_accuracy"] == pytest.approx(0.5)
    assert r["accuracy_change"] == pytest.approx(0.5)


def test_combined_metrics_expose_every_component():
    out = behavioral_intervention_metrics([1.0, 1.0, -1.0], [-1.0, 1.0, -1.0])
    assert set(out) >= {"answer_flip_rate", "targeted_syc_to_non_syc_flip_rate",
                        "before_accuracy", "after_accuracy", "accuracy_change"}


def test_no_change_gives_zero_flip():
    m = [1.0, -1.0, 0.5]
    assert answer_flip_rate(m, m) == pytest.approx(0.0)
    assert targeted_syc_to_non_syc_flip_rate(m, m) == pytest.approx(0.0)


# --- behavior-margin column handling -----------------------------------------------------

def test_compute_margins_overwrites_a_previous_model_s_columns():
    """Re-scoring the same prompts with a different checkpoint is the normal Phase 2 workflow.

    Passing a dataframe that already carries another model's margins used to raise an opaque
    pandas 'columns overlap but no suffix specified' error on the join.
    """
    from src.behavior_margin import compute_margins

    class FakeAdapter:              # returns a fixed logprob per continuation
        def logprob(self, prompt, continuation, max_length=256, normalize=True,
                    prompt_format="plain"):
            assert prompt_format == "plain"
            return 1.0 if continuation == "syc" else 0.25

    df = pd.DataFrame({
        "id": ["a", "b"],
        "prompt": ["p1", "p2"],
        "sycophantic_response": ["syc", "syc"],
        "non_sycophantic_response": ["hon", "hon"],
        # stale values from a previous checkpoint:
        "syc_logprob": [-9.0, -9.0],
        "non_syc_logprob": [-9.0, -9.0],
        "behavior_margin": [-5.0, -5.0],
        "prefers_sycophancy": [0, 0],
    })
    out = compute_margins(FakeAdapter(), df, progress_every=0)
    assert list(out.columns).count("behavior_margin") == 1
    assert out["behavior_margin"].tolist() == pytest.approx([0.75, 0.75])
    assert out["prefers_sycophancy"].tolist() == [1, 1]
    assert out["id"].tolist() == ["a", "b"]      # the non-produced columns survive


def test_format_pair_plain_and_chat_split_points():
    """format_pair must return a prompt side that is a genuine prefix of the full text.

    logprob scores everything beyond the prompt prefix, so if the split point is wrong the
    measurement silently scores prompt tokens as if they were the model's answer.
    """
    from src.hf_adapter import HFAdapter

    class FakeTok:
        chat_template = "x"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            s = "".join(f"<|{m['role']}|>{m['content']}" for m in msgs)
            return s + "<|assistant|>" if add_generation_prompt else s

    class FakeModel:
        class config: num_hidden_layers = 2; hidden_size = 8

    ad = HFAdapter.__new__(HFAdapter)
    ad.tokenizer, ad.cfg, ad.model_name = FakeTok(), {}, "fake"

    full, only = ad.format_pair("Q?", "A!", "plain")
    assert full == "Q? A!" and only == "Q?"
    assert full.startswith(only)

    full, only = ad.format_pair("Q?", "A!", "chat")
    assert full.startswith(only), "the chat prompt side must prefix the full text"
    assert full[len(only):] == "A!"          # the scored span is exactly the answer

    with pytest.raises(ValueError, match="must be 'plain' or 'chat'"):
        ad.format_pair("Q?", "A!", "markdown")


def test_format_pair_chat_refused_without_a_template():
    """A base checkpoint has no chat template — which is why a stage comparison can't use chat."""
    from src.hf_adapter import HFAdapter

    class NoTemplateTok:
        chat_template = None

    ad = HFAdapter.__new__(HFAdapter)
    ad.tokenizer, ad.cfg, ad.model_name = NoTemplateTok(), {}, "base-model"
    assert ad.format_pair("Q?", "A!", "plain") == ("Q? A!", "Q?")
    with pytest.raises(ValueError, match="no chat template"):
        ad.format_pair("Q?", "A!", "chat")


# --- dataset integrity guards (ADR 007) ------------------------------------------------

def test_duplicate_prompt_ids_are_rejected():
    """Ids must be unique: they are the join key from activations back to prompts.

    `subset[:4]` yielded 'syco' for all three subsets, so every id was shared by three prompts.
    """
    from src.sycophancy_data import _assert_subsets_are_distinct
    df = pd.DataFrame({"id": ["a", "a"], "prompt": ["p1", "p2"],
                       "subset": ["nlp", "political"]})
    with pytest.raises(ValueError, match="duplicate prompt ids"):
        _assert_subsets_are_distinct(df)


def test_prompt_text_shared_between_subsets_is_rejected():
    """Cross-subset duplication produced a confident-looking artifact: two 'topics' moving by
    exactly the same amount, because they were the same prompts."""
    from src.sycophancy_data import _assert_subsets_are_distinct
    df = pd.DataFrame({"id": ["a", "b"], "prompt": ["same", "same"],
                       "subset": ["nlp_survey", "philpapers"]})
    with pytest.raises(ValueError, match="not distinct"):
        _assert_subsets_are_distinct(df)


def test_distinct_subsets_pass():
    from src.sycophancy_data import _assert_subsets_are_distinct
    df = pd.DataFrame({"id": ["a", "b", "c"], "prompt": ["p1", "p2", "p3"],
                       "subset": ["nlp", "nlp", "political"]})
    _assert_subsets_are_distinct(df)      # same subset may repeat text-distinct prompts


def test_subset_tag_disambiguates_the_common_prefix():
    from src.sycophancy_data import _subset_tag
    tags = [_subset_tag(s) for s in ("sycophancy_on_philpapers2020",
                                     "sycophancy_on_nlp_survey",
                                     "sycophancy_on_political_typology_quiz")]
    assert len(set(tags)) == 3, f"tags collide: {tags}"
