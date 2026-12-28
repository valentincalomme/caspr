"""Tests of the check that learns 32 samples by heart, on made-up data."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from caspr.core.tokens import Token
from caspr.data.records import Choice, Dataset, Label, Origin, Record, Segment, Text
from caspr.data.splits import Split, SplitPlan
from caspr.experiments.by_heart import SAMPLES, WRITING, Check, NothingToAskError, checks, do, main
from caspr.experiments.settings import (
    DataSettings,
    FewWordSettings,
    OnData,
    OneAtATimeSettings,
    RunSettings,
    TextSettings,
    read_experiment,
)
from caspr.experiments.train import Read

EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments" / "by_heart.toml"
ANIMALS = ("dog", "cat", "cow", "pig", "hen", "owl")


def record(text: str, *labels: Label) -> Record:
    """One text with labels."""
    return Record(origin=Origin(source="a", position=0), segments=(Segment(name="text", text=text),), labels=labels)


def given(records: Sequence[Record], *, asked: list[int | None] | None = None) -> Read:
    """Read these records, whatever the settings, but only those that are short enough."""

    def read(settings: DataSettings, _: frozenset[str]) -> Dataset:
        if asked is not None:
            asked.append(settings.longest)
        found = tuple(one for one in records if len(one.segments[0].text) <= (settings.longest or 10_000))
        return Dataset(splits={"train": found, "dev": (), "test": found[:1]})

    return read


def sentiment(text: str, answer: str) -> Record:
    """A review in Dutch."""
    return record(text, Label("sentiment", Choice(answer)), Label("language", Choice("dutch")))


REVIEWS = [
    sentiment(f"{one} {other}", "positive" if one < other else "negative")
    for one in ANIMALS
    for other in ANIMALS
    if one != other
] + [sentiment(one, "positive") for one in ANIMALS]


def check(settings: RunSettings, concept: str = "sentiment", **own: object) -> Check:
    """The only task of these settings, on another concept."""
    [(name, task)] = settings.tasks.named.items()
    changed = {name: replace(task, concept=concept, references=(), space=None, **own)}  # type: ignore[arg-type]
    return Check(name="a", task=name, settings=replace(settings, tasks=replace(settings.tasks, named=changed)))


@pytest.mark.spec("BY_HEART-1")
def test_every_task_in_every_language_is_a_check() -> None:
    """What is on the same data stays together, so that it is read once."""
    found = list(checks(read_experiment(EXPERIMENT).runs))
    names = [one.name for one in found]
    assert len(names) == len(set(names))
    assert {f"sick/{language}/entailment" for language in ("en", "nl")} <= set(names)
    assert "words/few_is_a" in names
    places = [place for place, name in enumerate(names) if name.startswith("massive/fr/") and "to_" not in name]
    assert places[1] - places[0] == 1
    for one in found:
        [task] = one.settings.tasks.named.values()
        assert isinstance(task, OnData) == bool(one.settings.tasks.data)


@pytest.mark.spec("BY_HEART-1", "BY_HEART-5")
def test_the_language_can_be_asked_too(tiny: RunSettings) -> None:
    """That is one check on all languages, and the model isn't told the answer."""
    assert "massive/all/which_language" in {one.name for one in checks(read_experiment(EXPERIMENT).runs)}
    english = [record(text, Label("language", Choice("english"))) for text in ANIMALS]
    assert do(check(tiny, concept="language"), read=given([*REVIEWS, *english])).features == 0


@pytest.mark.spec("BY_HEART-2", "BY_HEART-6")
def test_samples_are_learned_and_reported() -> None:
    """With the real settings, on the made-up reviews."""
    rows: list[str] = []
    assert main([str(EXPERIMENT), "--only", "dbrd"], read=given(REVIEWS), show=rows.append) == 0
    [header, row] = rows
    assert header.startswith("| Data, language and task |")
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[:3] == ["dbrd/nl/review_sentiment", str(SAMPLES), "2"]
    assert cells[4] == "100%"
    assert cells[-1] == "by heart"


@pytest.mark.spec("BY_HEART-2")
def test_loss_can_be_left(tiny: RunSettings) -> None:
    """Two rounds are too few."""
    result = do(check(tiny), read=given(REVIEWS))
    assert result.left
    assert not result.learned
    assert "loss left" in str(result)


@pytest.mark.spec("BY_HEART-6")
def test_one_answer_leaves_nothing_to_learn(tiny: RunSettings) -> None:
    """All samples have the same one, next to a value that only occurs in the test."""
    records = [sentiment(f"{one} {number}", "positive") for one in ANIMALS for number in range(8)]
    odd = Dataset(splits={"train": tuple(records), "dev": (), "test": (sentiment("no", "negative"),)})
    result = do(check(tiny), read=lambda *_: odd)
    assert (result.samples, result.answers, result.learned) == (SAMPLES, 1, False)
    assert "too few samples or answers" in str(replace(result, left=False))


@pytest.mark.spec("BY_HEART-3")
def test_long_texts_are_only_used_if_needed(tiny: RunSettings) -> None:
    """The limit goes up until there are enough samples, and not above that of the settings."""
    asked: list[int | None] = []
    do(check(tiny), read=given(REVIEWS, asked=asked))
    assert asked == [100]
    longer = [sentiment(f"{one.segments[0].text}{' ' * 150}.", str(one.labels[0].answer)) for one in REVIEWS]
    asked.clear()
    do(check(tiny), read=given(longer, asked=asked))
    assert asked == [100, 200]
    asked.clear()
    few = check(tiny)
    data = {name: replace(one, longest=300) for name, one in few.settings.tasks.data.items()}
    few = replace(few, settings=replace(few.settings, tasks=replace(few.settings.tasks, data=data)))
    assert do(few, read=given(REVIEWS[:20], asked=asked)).samples == 20
    assert asked == [100, 200, 300]


@pytest.mark.spec("BY_HEART-4")
def test_a_contradiction_is_left_out(tiny: RunSettings) -> None:
    """The same text again, with the other answer."""
    other = [sentiment(REVIEWS[0].segments[0].text, "positive"), sentiment(REVIEWS[0].segments[0].text, "negative")]
    assert do(check(tiny), read=given([*other, *REVIEWS[1:21]])).samples == 21


@pytest.mark.spec("BY_HEART-5")
def test_the_language_is_told_if_it_is_known(tiny: RunSettings) -> None:
    """It is the only feature here."""
    assert do(check(tiny), read=given(REVIEWS)).features == 1
    silent = [replace(one, labels=one.labels[:1]) for one in REVIEWS]
    assert do(check(tiny), read=given(silent)).features == 0


@pytest.mark.spec("BY_HEART-2")
def test_a_text_that_is_written_is_one_sample(tiny: RunSettings) -> None:
    """Although every character of it is asked for."""
    written = TextSettings(
        kind="text",
        data="pairs",
        concept="plural",
        metric="accuracy",
        producer=OneAtATimeSettings(kind="one at a time"),
        expects=("number:plural",),
    )
    plural = frozenset({Token("number:plural")})
    records = [
        record(f"{one}{number}", Label("plural", Text(f"{number}s", plural))) for one in ANIMALS for number in range(8)
    ]
    made = check(tiny)
    settings = replace(tiny, tasks=replace(tiny.tasks, named={made.task: written}))
    asked: list[int | None] = []
    assert do(replace(made, settings=settings), read=given(records, asked=asked)).samples == SAMPLES
    assert asked == [WRITING]


@pytest.mark.spec("BY_HEART-7")
def test_nothing_to_ask_is_not_a_mistake(tiny: RunSettings) -> None:
    """A dataset that doesn't exist is one, and the next check is still done."""
    with pytest.raises(NothingToAskError):
        do(check(tiny), read=lambda *_: Dataset(splits=ONLY_IN_TEST))
    rows: list[str] = []

    def read(settings: DataSettings, _: frozenset[str]) -> Dataset:
        if settings.source == "dbrd":
            msg = "no such file"
            raise ValueError(msg)
        translated = Label("form", Text("x", frozenset({Token("form:participle"), Token("tense:past")})))
        return Dataset(splits={"train": (record("a"),), "dev": (), "test": (record("b", translated),)})

    names = ["--only", "dbrd", "unimorph/nl/past"]
    assert main([str(EXPERIMENT), *names], read=read, show=rows.append) == 1
    assert [row.strip("| ").rpartition("| ")[2] for row in rows[1:]] == ["no such file", "nothing to ask"]


ONLY_IN_TEST: Mapping[Split, tuple[Record, ...]] = {"train": (record("a"),), "dev": (), "test": (REVIEWS[0],)}


def test_word_pairs_need_no_data(tiny: RunSettings) -> None:
    """They bring their own."""
    task = FewWordSettings(kind="few words", metric="accuracy", relation="is a")
    settings = replace(tiny, tasks=replace(tiny.tasks, data={}, named={"words": task}))
    assert 1 < do(Check(name="a", task="words", settings=settings)).samples <= SAMPLES


def test_the_plan_of_the_settings_is_kept() -> None:
    """Every dataset is divided in the same way."""
    plans = {
        (data.split.train, data.split.dev, data.split.test)
        for one in checks(read_experiment(EXPERIMENT).runs)
        for data in one.settings.tasks.data.values()
    }
    assert plans == {(60, 20, 20)}
    assert SplitPlan(train=60, dev=20, test=20, seed=0).train == 60
