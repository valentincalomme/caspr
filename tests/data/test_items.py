"""Tests of items, and of giving them a split."""

import pytest

from caspr.core.tokens import Token
from caspr.data.items import Dropped, Item, Label, Origin, divide, take
from caspr.data.segments import Segment
from caspr.data.splits import SplitPlan

ORIGIN = Origin(source="made up", item="1", line=1, language="en")
PLAN = SplitPlan(train=50, dev=25, test=25, seed=0)


def text(own: str, *labels: Label, belongs_with: frozenset[str] = frozenset()) -> Item:
    """An item with one segment."""
    segment = Segment(token=Token(segment="text"), text=own)
    return Item(origin=ORIGIN, segments=(segment,), labels=labels, belongs_with=belongs_with)


def topic(name: str) -> Label:
    """A label about all of the text."""
    return Label(field="topic", value=Token(topic=name))


@pytest.mark.spec("ITEMS-1")
def test_items_with_and_without_labels_go_together() -> None:
    """The values of a field are those that occur, in a fixed order."""
    items = [text("one", topic("sport")), text("two"), text("three", topic("food"), topic("sport"))]
    dataset = divide(items, PLAN)
    assert sorted(item.segments[0].text for item in dataset.items()) == ["one", "three", "two"]
    assert dataset.values("topic") == (Token(topic="food"), Token(topic="sport"))
    assert items[1].about("topic") == ()


@pytest.mark.spec("ITEMS-3")
def test_texts_that_belong_together_get_the_same_split() -> None:
    """Whatever the seed. Without that, some of the pairs would be divided."""
    items = [text(f"{language} {n}", belongs_with=frozenset({f"meaning {n}"})) for n in range(20) for language in "ab"]
    for seed in range(5):
        dataset = divide(items, SplitPlan(train=50, dev=25, test=25, seed=seed))
        numbers = [{item.segments[0].text[2:] for item in own} for own in dataset.splits.values()]
        assert sum(map(len, numbers)) == 20


@pytest.mark.spec("ITEMS-4")
def test_a_stratified_plan_also_holds_for_fewer_items() -> None:
    """Items with both labels are a kind of their own."""
    kinds = [(topic("a"),), (topic("b"),), (topic("a"), topic("b"))]
    items = [text(str(n), *kinds[n % 3]) for n in range(60)]
    plan = SplitPlan(train=50, dev=25, test=25, seed=0, stratified_by="topic")
    train = divide(items, plan).splits["train"]
    some = take(train, 6, plan=plan)
    assert [sum(item.labels == kind for item in some) for kind in kinds] == [2, 2, 2]
    assert len(take(train, 6, plan=PLAN)) == 6


@pytest.mark.spec("ITEMS-5")
def test_the_report_counts_everything() -> None:
    """Items per split, labels per split, and what was dropped."""
    dataset = divide([text("one", topic("sport"))], PLAN, dropped=[Dropped(origin=ORIGIN, reason="empty text")])
    assert dataset.report().splitlines() == [
        "1 items, 1 dropped",
        "train: 1",
        "dev: 0",
        "test: 0",
        "train topic topic:sport: 1",
        "dropped, empty text: 1",
    ]
