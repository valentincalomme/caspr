"""Tests of splitting by text."""

from collections import Counter
from dataclasses import replace
from typing import Literal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.data.splits import Items, Split, SplitPlan, split_by_name, split_by_text

LETTERS = "abcdefghijklmnop"
EXAMPLES = st.lists(
    st.tuples(st.sets(st.sampled_from(LETTERS), min_size=1, max_size=3), st.sampled_from(["yes", "no"])),
    min_size=1,
    max_size=30,
)
PLAN = SplitPlan(kind="random", train=70, dev=10, test=20, seed=0)
KINDS = pytest.mark.parametrize("kind", ["random", "stratified"])
# A hundred examples that share nothing. One in five is a yes
APART, LABELS = [{str(number)} for number in range(100)], ["no", "no", "yes", "no", "no"] * 20


def shares(dev: int, test: int) -> tuple[int, int, int]:
    """Percentages for training, development and test."""
    return 100 - dev - test, dev, test


@pytest.mark.spec("SPLITS-1", "SPLITS-2", "SPLITS-3")
@KINDS
@given(examples=EXAMPLES, dev=st.integers(0, 40), test=st.integers(1, 40), seed=st.integers(0, 99))
def test_no_text_is_in_two_splits(
    kind: Literal["random", "stratified"], examples: list[tuple[set[str], str]], dev: int, test: int, seed: int
) -> None:
    """Whatever the examples share, and whatever percentages are asked for."""
    texts, labels = [own for own, _ in examples], [label for _, label in examples]
    train, dev, test = shares(dev, test)
    splits = split_by_text(texts, labels, SplitPlan(kind=kind, train=train, dev=dev, test=test, seed=seed))
    assert len(splits) == len(texts)
    assert None not in splits
    assert splits.count("test") <= len(texts) * test / 100
    assert splits.count("dev") <= len(texts) * dev / 100
    for text in LETTERS:
        assert len({split for split, own in zip(splits, texts, strict=True) if text in own}) <= 1


@pytest.mark.spec("SPLITS-1")
def test_a_text_can_connect_examples_in_steps() -> None:
    """The first and the last share nothing, but the one in between shares a text with both."""
    texts = [{"a", "b"}, {"c", "d"}, {"b", "c"}, {"x"}, {"y"}]
    first, last, between, *_ = split_by_text(texts, ["yes"] * 5, replace(PLAN, train=60, dev=0, test=40))
    assert first == last == between == "train"


@pytest.mark.spec("SPLITS-3", "SPLITS-4")
@KINDS
def test_separate_examples_fill_the_percentages_exactly(kind: Literal["random", "stratified"]) -> None:
    """And another seed puts other examples in the test."""
    plan = replace(PLAN, kind=kind)
    splits = split_by_text(APART, LABELS, plan)
    assert (splits.count("train"), splits.count("dev"), splits.count("test")) == (70, 10, 20)
    assert splits == split_by_text(APART, LABELS, plan)
    assert splits != split_by_text(APART, LABELS, replace(plan, seed=1))


@pytest.mark.spec("SPLITS-5")
@KINDS
@pytest.mark.parametrize("seed", range(5))
def test_the_largest_group_is_in_training(kind: Literal["random", "stratified"], seed: int) -> None:
    """In the test, one group would decide much of the score."""
    texts = [{"a"}, {"b"}, {"same"}, {"same"}, {"same"}]
    plan = SplitPlan(kind=kind, train=20, dev=0, test=80, seed=seed)
    assert split_by_text(texts, ["yes"] * 5, plan)[2:] == ["train"] * 3


@pytest.mark.spec("SPLITS-7", "SPLITS-8")
@pytest.mark.parametrize("seed", range(5))
def test_a_stratified_split_keeps_the_share_of_every_label(seed: int) -> None:
    """One in five is a yes, in every split and also when only half of each is used."""
    splits = split_by_text(
        APART, LABELS, replace(PLAN, kind="stratified", train_items=35, dev_items=5, test_items=10, seed=seed)
    )
    found = Counter(zip(splits, LABELS, strict=True))
    assert {split: (found[split, "yes"], found[split, "no"]) for split in ("train", "dev", "test")} == {
        "train": (7, 28),
        "dev": (1, 4),
        "test": (2, 8),
    }


@pytest.mark.spec("SPLITS-7")
def test_a_random_split_leaves_the_labels_to_chance() -> None:
    """The number of yes in the test differs between seeds."""
    tests = [split_by_text(APART, LABELS, replace(PLAN, seed=seed)) for seed in range(10)]
    assert len({sum(s == "test" and x == "yes" for s, x in zip(own, LABELS, strict=True)) for own in tests}) > 1


@pytest.mark.spec("SPLITS-8")
@KINDS
def test_fewer_training_items_change_nothing_else(kind: Literal["random", "stratified"]) -> None:
    """The smaller part lies within the larger one, and development and test stay as they are."""

    def split(items: Items) -> dict[Split | None, set[int]]:
        splits = split_by_text(APART, LABELS, replace(PLAN, kind=kind, train_items=items))
        return {name: {place for place, own in enumerate(splits) if own == name} for name in ("train", "dev", "test")}

    few, more, everything = split(10), split(30), split("all")
    assert [len(own["train"]) for own in (few, more, everything)] == [10, 30, 70]
    assert few["train"] < more["train"] < everything["train"]
    assert few["dev"] == more["dev"] == everything["dev"]
    assert few["test"] == more["test"] == everything["test"]


@pytest.mark.spec("SPLITS-9")
def test_a_plan_that_can_not_be_carried_out_is_refused() -> None:
    """With what is wrong with it."""
    with pytest.raises(ValueError, match="100 percent together, got 110"):
        replace(PLAN, test=30)
    with pytest.raises(ValueError, match="at least 1 percent"):
        replace(PLAN, train=90, test=0)
    with pytest.raises(ValueError, match="dev_items has to be at least 1, got 0"):
        replace(PLAN, dev_items=0)
    with pytest.raises(ValueError, match="train_items asks for 71 items, and train has only 70"):
        split_by_text(APART, LABELS, replace(PLAN, train_items=71))


@pytest.mark.spec("SPLITS-6")
def test_a_name_always_has_the_same_split() -> None:
    """Whatever other names there are."""
    names = [f"concept {number}" for number in range(2000)]
    counts = Counter(split_by_name(name) for name in names)
    assert [split_by_name(name) for name in names] == [split_by_name(name) for name in names]
    assert 150 < counts["test"] < 250
    assert 150 < counts["dev"] < 250
