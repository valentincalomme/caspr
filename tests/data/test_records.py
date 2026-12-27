"""Tests of records, and of giving them a split."""

import pytest

from caspr.core.requests import Rank
from caspr.core.tokens import Token
from caspr.data.records import At, Choice, Dropped, Label, Origin, Record, Segment, Text, divide, take
from caspr.data.splits import SplitPlan

ORIGIN = Origin(source="made up", position=1)
PLAN = SplitPlan(train=50, dev=25, test=25, seed=0)


def text(own: str, *labels: Label, belongs_with: frozenset[str] = frozenset()) -> Record:
    """A record with one segment."""
    return Record(origin=ORIGIN, segments=(Segment(name="text", text=own),), labels=labels, belongs_with=belongs_with)


def topic(name: str) -> Label:
    """A label about the whole record."""
    return Label("topic", Choice(name))


@pytest.mark.spec("RECORDS-1")
def test_records_with_and_without_labels_go_together() -> None:
    """The values of a concept are those that occur, also as a second best, in a fixed order."""
    second_best = Label("topic", Choice("sport", then=(("art",), ("war", "food"))))
    records = [text("one", topic("sport")), text("two"), text("three", topic("food"), second_best)]
    dataset = divide(records, PLAN)
    assert sorted(record.segments[0].text for record in dataset.records()) == ["one", "three", "two"]
    assert dataset.values("topic") == ("art", "food", "sport", "war")
    assert dataset.concepts == {"topic"}
    assert records[1].about("topic") == ()


@pytest.mark.spec("RECORDS-1")
def test_the_characters_of_labels_are_kept_apart() -> None:
    """A translation can have letters that no text has. What is hidden in a text is not compared with those."""
    french = Token(language="french")
    translation = Label("translation", Text("éa", frozenset({french})))
    dataset = divide([text("ab", topic("sport"), translation, Label("translation", Text("ß")))], PLAN)
    assert dataset.characters == ("a", "b")
    assert dataset.written("translation", frozenset({french})) == ("a", "é")
    assert dataset.written("topic", frozenset()) == ()
    assert dataset.values("translation") == ()


@pytest.mark.spec("RECORDS-6")
def test_a_place_covers_what_lies_inside_it() -> None:
    """A whole segment only covers itself: a label about a sentence says nothing about each of its words."""
    stretch = At(0, 2, 8)
    assert [stretch.covers(At(0, start, end)) for start, end in ((2, 8), (3, 5), (1, 5), (5, 9))] == [
        True,
        True,
        False,
        False,
    ]
    assert not stretch.covers(At(1, 3, 5))
    assert not stretch.covers(None)
    assert At(1).covers(At(1))
    assert not At(1).covers(At(1, 0, 1))
    assert not stretch.covers(At(0))


@pytest.mark.spec("RECORDS-6")
@pytest.mark.parametrize(("start", "end"), [(2, None), (None, 2), (2, 2), (3, 2), (-1, 2)])
def test_half_a_place_is_refused(start: int | None, end: int | None) -> None:
    """A place is a whole segment, or a stretch with at least one character."""
    with pytest.raises(ValueError, match="a start before its end or neither"):
        At(0, start, end)


@pytest.mark.spec("RECORDS-6")
@pytest.mark.parametrize("at", [At(1), At(0, 2, 6)])
def test_a_label_outside_the_text_is_refused(at: At) -> None:
    """A mistake in an adapter shows up here, and not as a strange example."""
    with pytest.raises(ValueError, match="which is not in the text"):
        text("hello", Label("entity", Choice("place"), at))


def test_a_record_without_text_is_refused() -> None:
    """There would be nothing to ask about."""
    with pytest.raises(ValueError, match="has no text"):
        Record(origin=ORIGIN, segments=())


def test_words_and_punctuation_have_places() -> None:
    """In every segment. Spaces belong to no word."""
    record = Record(origin=ORIGIN, segments=(Segment(name="a", text="Hé, jij!"), Segment(name="b", text=" ja")))
    found = [record.segments[at.segment].text[at.start : at.end] for at in record.words()]
    assert found == ["Hé", ",", "jij", "!", "ja"]
    assert record.words()[-1] == At(1, 1, 3)


@pytest.mark.spec("RECORDS-8")
@pytest.mark.parametrize(
    ("written", "words"),
    [
        ("叫我 5點", ["叫", "我", "5", "點"]),
        ("ソング。", ["ソ", "ン", "グ", "。"]),
        ("मुझे कल", ["मुझे", "कल"]),
        ("\u0645\u064e\u0631\u0652 \u0628", ["\u0645\u064e\u0631\u0652", "\u0628"]),
        ("50% ok_1", ["50", "%", "ok_1"]),
    ],
)
def test_words_in_every_script(written: str, words: list[str]) -> None:
    """Chinese and Japanese have no spaces, and Hindi and Arabic have signs that belong to the letter before."""
    found = Record(origin=ORIGIN, segments=(Segment(name="a", text=written),)).words()
    assert [written[at.start : at.end] for at in found] == words


@pytest.mark.spec("RECORDS-3")
def test_texts_that_belong_together_get_the_same_split() -> None:
    """Whatever the seed. Without that, some of the pairs would be divided."""
    records = [
        text(f"{language} {n}", belongs_with=frozenset({f"meaning {n}"})) for n in range(20) for language in "ab"
    ]
    for seed in range(5):
        dataset = divide(records, SplitPlan(train=50, dev=25, test=25, seed=seed))
        numbers = [{record.segments[0].text[2:] for record in own} for own in dataset.splits.values()]
        assert sum(map(len, numbers)) == 20


@pytest.mark.spec("RECORDS-4")
def test_a_stratified_plan_also_holds_for_fewer_records() -> None:
    """Records with both labels are a kind of their own."""
    kinds = [(topic("a"),), (topic("b"),), (topic("a"), topic("b"))]
    records = [text(str(n), *kinds[n % 3]) for n in range(60)]
    plan = SplitPlan(train=50, dev=25, test=25, seed=0, stratified_by="topic")
    train = divide(records, plan).splits["train"]
    for part in range(3):
        some = take(train, 9, plan=plan, part=part)
        assert all(2 <= sum(record.labels == kind for record in some) <= 4 for kind in kinds)
    assert len(take(train, 6, plan=PLAN)) == 6


@pytest.mark.spec("RECORDS-7")
def test_another_part_has_other_records() -> None:
    """Four parts of a quarter have nothing in common, and a smaller number stays a part of a larger one."""
    records = [text(str(n)) for n in range(40)]
    parts = [take(records, 10, plan=PLAN, part=part) for part in range(4)]
    assert len({record.segments[0].text for part in parts for record in part}) == 40
    for part in range(4):
        few = take(records, 4, plan=PLAN, part=part)
        assert all(record in parts[part] for record in few)
    assert take(records, 40, plan=PLAN, part=3) == records


@pytest.mark.spec("RECORDS-5")
def test_the_report_counts_everything() -> None:
    """Records per split, labels per split, and what was dropped. Texts are counted together."""
    labels = topic("sport"), Label("translation", Text("un")), Label("quality", Rank(2), At(0))
    dataset = divide([text("one", *labels)], PLAN, dropped=[Dropped(origin=ORIGIN, reason="empty text")])
    assert dataset.report().splitlines() == [
        "1 records, 1 dropped",
        "train: 1",
        "dev: 0",
        "test: 0",
        "train quality rank 2: 1",
        "train topic sport: 1",
        "train translation text: 1",
        "dropped, empty text: 1",
    ]


def test_a_text_can_say_what_it_is_like() -> None:
    """Two translations of one sentence differ in their language."""
    english, french = (Text("oui", frozenset({Token(language=name)})) for name in ("english", "french"))
    assert english != french
