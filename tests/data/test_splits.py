"""Tests of splitting by text."""

from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.data.splits import split_by_name, split_by_text

EXAMPLES = st.lists(st.sets(st.sampled_from("abcdefghijklmnop"), min_size=1, max_size=3), min_size=1, max_size=30)


@pytest.mark.spec("SPLITS-1", "SPLITS-2", "SPLITS-3")
@given(texts=EXAMPLES, test=st.integers(0, 10), dev=st.integers(0, 10), seed=st.integers(0, 99))
def test_no_text_is_in_two_splits(texts: list[set[str]], test: int, dev: int, seed: int) -> None:
    """Whatever the examples share, and whatever sizes are asked for."""
    splits = split_by_text(texts, test=test, dev=dev, seed=seed)
    assert len(splits) == len(texts)
    assert splits.count("test") <= test
    assert splits.count("dev") <= dev
    for text in "abcdefghijklmnop":
        assert len({split for split, own in zip(splits, texts, strict=True) if text in own}) <= 1


@pytest.mark.spec("SPLITS-1")
def test_a_text_can_connect_examples_in_steps() -> None:
    """The first and the last share nothing, but the one in between shares a text with both."""
    texts = [{"a", "b"}, {"c", "d"}, {"b", "c"}, {"x"}, {"y"}]
    first, last, between, *_ = split_by_text(texts, test=2, dev=0, seed=0)
    assert first == last == between == "train"


@pytest.mark.spec("SPLITS-3", "SPLITS-4")
def test_separate_examples_fill_the_sizes_exactly() -> None:
    """And another seed puts other examples in the test."""
    texts = [{str(number)} for number in range(100)]
    splits = split_by_text(texts, test=20, dev=10, seed=0)
    assert (splits.count("test"), splits.count("dev"), splits.count("train")) == (20, 10, 70)
    assert splits == split_by_text(texts, test=20, dev=10, seed=0)
    assert splits != split_by_text(texts, test=20, dev=10, seed=1)


@pytest.mark.spec("SPLITS-5")
@pytest.mark.parametrize("seed", range(5))
def test_the_largest_group_is_in_training(seed: int) -> None:
    """In the test, one group would decide much of the score."""
    texts = [{"a"}, {"b"}, {"same"}, {"same"}, {"same"}]
    assert split_by_text(texts, test=4, dev=0, seed=seed)[2:] == ["train"] * 3


@pytest.mark.spec("SPLITS-6")
def test_a_name_always_has_the_same_split() -> None:
    """Whatever other names there are."""
    names = [f"concept {number}" for number in range(2000)]
    counts = Counter(split_by_name(name) for name in names)
    assert [split_by_name(name) for name in names] == [split_by_name(name) for name in names]
    assert 150 < counts["test"] < 250
    assert 150 < counts["dev"] < 250
