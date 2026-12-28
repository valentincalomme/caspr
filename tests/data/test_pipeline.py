"""Tests of the way from raw records to examples: sources, adapters, filters and chains."""

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pyarrow as pa  # type: ignore[import-untyped]
import pytest
from pyarrow import parquet

from caspr.core.tokens import Token
from caspr.data.adapters import (
    Adapter,
    Constant,
    Corpus,
    Derive,
    Length,
    Take,
    TakeSegment,
    UnusableError,
    read_together,
)
from caspr.data.chains import Chain
from caspr.data.prepare import CHANGES, ChangeText
from caspr.data.records import At, Choice, Dropped, Label, Origin, Record, Segment, Text, divide
from caspr.data.sources import ListSource, Polled, Raw, collect, lines_source, parquet_source, table_source
from caspr.data.splits import SplitPlan
from caspr.data.tasks import Annotator, Task
from caspr.model.producer import OneAtATime

PLAN = SplitPlan(train=60, dev=20, test=20, seed=0)
RAW: list[Raw] = [
    {"id": n, "zin": f"zin nummer {n}", "sterren": 1 + n % 5, "taal": "nl", "engels": f"sentence number {n}"}
    for n in range(10)
]
ADAPTER = Adapter(
    segments=(TakeSegment(key="zin", into="text"),),
    labels=(Take(key="sterren", into="rating"), Constant(into="language", answer=Choice("dutch"))),
    name="id",
)
RATING = Task(concept="rating", answer=Choice)


class Feed:
    """A source without an end. Now and then it has nothing."""

    def __init__(self, *batches: int) -> None:
        """Take how many records it has at every request."""
        self.left = list(batches)
        self.asked: list[tuple[int, str | None]] = []

    def poll(self, *, at_most: int, cursor: str | None = None) -> Polled[Raw]:
        """Give what there is."""
        self.asked.append((at_most, cursor))
        count = min(self.left.pop(0), at_most) if self.left else 0
        start = int(cursor or 0)
        return Polled(records=tuple(RAW[start : start + count]), cursor=str(start + count))


@pytest.mark.spec("PIPELINE-1")
def test_a_source_goes_on_where_it_stopped() -> None:
    """It says when nothing will follow, and every record can be looked up by its position."""
    source = ListSource("abcde")
    first = source.poll(at_most=2)
    rest = source.poll(at_most=10, cursor=first.cursor)
    assert (first.records, first.exhausted) == (("a", "b"), False)
    assert (rest.records, rest.exhausted) == (("c", "d", "e"), True)
    assert (len(source), source[3]) == (5, "d")


@pytest.mark.spec("PIPELINE-2")
def test_a_feed_without_an_end_needs_a_number() -> None:
    """It stops at that number, or when there is nothing right now. It never waits."""
    with pytest.raises(ValueError, match="say how many to take at most"):
        collect(Feed(3))
    feed = Feed(3, 3, 3)
    assert collect(feed, at_most=5) == RAW[:5]
    assert feed.asked == [(5, None), (2, "3")]
    assert collect(Feed(3, 0, 3), at_most=9) == RAW[:3]


@pytest.mark.spec("PIPELINE-2")
def test_a_long_list_is_read_in_parts() -> None:
    """All of it, or as many as asked."""
    source = ListSource(range(2500))
    assert collect(source) == list(range(2500))
    assert collect(source, at_most=1200) == list(range(1200))
    assert collect(ListSource[int]([])) == []


@pytest.mark.spec("PIPELINE-3")
def test_formats_give_the_same_raw_records(tmp_path: Path) -> None:
    """A table with commas, one with tabs in which quotes mean nothing, and a JSON object on every line."""
    rows = [{"a": 'x "y"', "b": "1"}, {"a": "z, z", "b": "2"}]
    (tmp_path / "one.csv").write_text('a,b\n"x ""y""",1\n"z, z",2\n', encoding="utf-8")
    (tmp_path / "one.tsv").write_text('a\tb\nx "y"\t1\nz, z\t2\n', encoding="utf-8")
    (tmp_path / "one.jsonl").write_text("\n\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    assert collect(table_source(tmp_path / "one.csv")) == rows
    assert collect(table_source(tmp_path / "one.tsv", delimiter="\t", quotes=False)) == rows
    assert collect(lines_source(tmp_path / "one.jsonl")) == rows
    parquet.write_table(pa.Table.from_pylist(rows), tmp_path / "one.parquet")
    assert collect(parquet_source(tmp_path / "one.parquet")) == rows
    (tmp_path / "one.jsonl").write_text("{}\n[1]", encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 2 of .*one\.jsonl is not an object"):
        lines_source(tmp_path / "one.jsonl")


def adapt(adapter: Adapter, raw: Raw) -> Record | Dropped:
    """One raw record."""
    return adapter.adapt(raw, source="made up", position=7)


@pytest.mark.spec("PIPELINE-4")
def test_an_adapter_says_what_fields_mean() -> None:
    """Two columns, a computed label with a place, and a label for all."""

    def first_word(raw: Raw) -> Iterator[tuple[Choice, At]]:
        yield Choice("noun"), At(0, 0, str(raw["zin"]).index(" "))

    adapter = Adapter(
        segments=(TakeSegment(key="zin", into="text"),),
        labels=(
            Take(key="sterren", into="rating"),
            Take(key="taal", into="language", values={"nl": "dutch"}),
            Take(key="engels", into="translation", answer=Text),
            Derive(into="word", function=first_word),
            Constant(into="domain", answer=Choice("reviews"), at=At(0)),
        ),
        belongs_with=("engels",),
        clean=str.upper,
        name="id",
    )
    made = adapt(adapter, RAW[3])
    assert isinstance(made, Record)
    assert [(segment.name, segment.text) for segment in made.segments] == [("text", "ZIN NUMMER 3")]
    assert made.labels == (
        Label("rating", Choice("4")),
        Label("language", Choice("dutch")),
        Label("translation", Text("sentence number 3")),
        Label("word", Choice("noun"), At(0, 0, 3)),
        Label("domain", Choice("reviews"), At(0)),
    )
    assert made.texts() == {"ZIN NUMMER 3", "SENTENCE NUMBER 3"}
    assert (made.origin.source, made.origin.position, made.origin.name) == ("made up", 7, "3")
    assert adapter.provides == {"rating", "language", "translation", "word", "domain"}


def refuse(_: Raw) -> Iterator[tuple[Choice, None]]:
    """A computed label that can't be computed."""
    reason = "no tree"
    raise UnusableError(reason)


@pytest.mark.spec("PIPELINE-5")
@pytest.mark.parametrize(
    ("operation", "change", "reason"),
    [
        (Take(key="sterren", into="rating"), {"zin": "  "}, "empty text"),
        (Take(key="sterren", into="rating"), {"zin": None}, "empty text"),
        (Take(key="sterren", into="rating"), {"sterren": None}, "no rating"),
        (Take(key="sterren", into="rating", values={"1": "one"}), {"sterren": 9}, "unknown rating"),
        (Derive(into="tree", function=refuse), {}, "no tree"),
    ],
)
def test_noise_is_dropped_with_a_reason(operation: Take | Derive, change: dict[str, object], reason: str) -> None:
    """One bad line doesn't stop a run, and it doesn't disappear in silence either."""
    adapter = Adapter(segments=(TakeSegment(key="zin", into="text"),), labels=(operation,))
    dropped = adapt(adapter, {**RAW[0], **change})
    assert isinstance(dropped, Dropped)
    assert (dropped.reason, dropped.origin.position) == (reason, 7)


@pytest.mark.spec("PIPELINE-5")
def test_a_mistake_in_an_adapter_is_an_error() -> None:
    """A field that doesn't exist would otherwise drop every record."""
    with pytest.raises(ValueError, match="there is no field 'text', only id, zin, sterren"):
        adapt(Adapter(segments=(TakeSegment(key="text", into="text"),)), RAW[0])
    with pytest.raises(ValueError, match="at least one segment"):
        Adapter(segments=())


@pytest.mark.spec("PIPELINE-6")
def test_filters_count_what_they_drop() -> None:
    """The first filter that says no gives the reason."""
    raw = [{**RAW[0], "zin": "x" * length} for length in (2, 5, 9)]
    corpus = Corpus(
        name="made up", open=lambda: ListSource(raw), adapter=ADAPTER, filters=(Length(at_least=3), Length(at_most=8))
    )
    dataset = corpus.read(PLAN)
    assert [record.segments[0].text for record in dataset.records()] == ["xxxxx"]
    assert [(drop.origin.position, drop.reason) for drop in dataset.dropped] == [
        (0, "under 3 characters"),
        (2, "not 1 to 8 characters"),
    ]


def corpus(open_: Callable[[], ListSource[Raw]] = lambda: ListSource(RAW)) -> Corpus:
    """The ten made-up records."""
    return Corpus(name="made up", open=open_, adapter=ADAPTER)


@pytest.mark.spec("PIPELINE-7")
def test_a_missing_label_is_found_before_reading() -> None:
    """The file isn't even opened."""

    def opened() -> ListSource[Raw]:
        pytest.fail("the source was opened")

    with pytest.raises(ValueError, match="'made up' doesn't provide the label quality, only: language, rating"):
        corpus(opened).read(PLAN, needs=frozenset({"quality", "rating"}))


@pytest.mark.spec("PIPELINE-7")
def test_a_chain_refuses_data_without_its_labels() -> None:
    """Also if the data was not read by a corpus."""
    quality = Annotator(tasks=(Task(concept="quality", answer=Choice),))
    with pytest.raises(ValueError, match="'quality-nl' doesn't provide the label quality"):
        Chain(name="quality-nl", data=corpus().read(PLAN), annotator=quality)


@pytest.mark.spec("PIPELINE-8")
def test_all_chains_on_one_dataset_share_its_splits() -> None:
    """One asks for a label, and the other makes its own."""
    dataset = corpus().read(PLAN)
    prepare = ChangeText(concept="typo", change=CHANGES["typo"])
    typo = Task(concept="typo", answer=Choice, candidates=("yes", "no"))
    chains = [
        Chain(name="rating", data=dataset, annotator=Annotator(tasks=(RATING,))),
        Chain(name="typo", data=dataset, annotator=Annotator(tasks=(typo,), prepare=prepare), alone=True),
    ]
    for split, count in {"train": 6, "dev": 2, "test": 2}.items():
        for chain in chains:
            records = chain.records(split)  # type: ignore[arg-type]  # the three names of splits
            assert records == list(dataset.splits[split])  # type: ignore[index]
            assert len(chain.examples(records, seed="0")) == count
    assert chains[0].renewed(chains[0].records("train"), seed="0") is None
    renewed = chains[1].renewed(chains[1].records("train"), seed="0")
    assert renewed is not None
    assert len(renewed) == 6


@pytest.mark.spec("PIPELINE-8")
def test_a_chain_knows_the_values_in_its_data() -> None:
    """Those are the candidates of a task that lists none. Adding a language needs no change to the task."""
    chain = Chain(name="rating", data=corpus().read(PLAN), annotator=Annotator(tasks=(RATING,)))
    assert chain.spaces["rating"] == ("1", "2", "3", "4", "5")
    assert "z" in chain.spaces["character"]
    [example, *_] = chain.examples(chain.records("train"), seed="0")
    assert len(example.targets[0].candidates) == 5


@pytest.mark.spec("PIPELINE-8")
def test_a_text_is_written_with_the_characters_of_texts_like_it() -> None:
    """So a translation into French is not compared with the letters of other languages."""
    french, greek = (frozenset({Token(language=one)}) for one in ("french", "greek"))
    labels = (Label("translation", Text("é", french)), Label("translation", Text("π", greek)))
    records = [
        Record(origin=Origin(source="a", position=number), segments=(Segment(name="a", text="x"),), labels=labels)
        for number in range(2)
    ]
    data = divide(records, PLAN)
    writing = Task(concept="translation", answer=Text, expects=french)
    annotator = Annotator(tasks=(writing,), producer=OneAtATime())
    assert Chain(name="a", data=data, annotator=annotator).spaces["character"] == ("é",)


def numbers(name: str, wanted: range) -> Corpus:
    """A dataset with these numbers as texts."""
    return Corpus(
        name=name,
        open=lambda: ListSource([{"text": str(number)} for number in wanted]),
        adapter=Adapter(segments=(TakeSegment(key="text", into="text"),)),
    )


@pytest.mark.spec("PIPELINE-9")
def test_datasets_that_are_read_together_keep_their_splits() -> None:
    """The second one has some texts of the first, and chance put a few of those in another split."""
    first, second = numbers("a", range(100)), numbers("b", range(50, 150))
    alone = first.read(PLAN)
    both = read_together([first, second], PLAN)
    for split, records in both.splits.items():
        assert tuple(record for record in records if record.origin.source == "a") == alone.splits[split]
    texts = [{record.segments[0].text for record in records} for records in both.splits.values()]
    assert sum(map(len, texts)) == len(set().union(*texts)) == 150
    assert {drop.reason for drop in both.dropped} == {"its text is in another split"}
    assert {drop.origin.source for drop in both.dropped} == {"b"}
