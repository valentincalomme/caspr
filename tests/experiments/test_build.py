"""Tests of turning settings into word pairs from real sources. The sources themselves are made up here."""

from dataclasses import replace
from pathlib import Path

import pytest

from caspr.core.requests import Example
from caspr.core.tokens import Token
from caspr.data.tasks import YES
from caspr.data.wordnet import Meaning, Wordnet
from caspr.experiments import build as module
from caspr.experiments.build import build_annotator, build_features, build_word_pairs
from caspr.experiments.settings import (
    AllAtOnceSettings,
    FeatureSettings,
    FileSettings,
    InRoundsSettings,
    OneAtATimeSettings,
    OneProducer,
    RealWordSettings,
    TextSettings,
)
from caspr.model.producer import AllAtOnce, InRounds, OneAtATime, Producer

TOP = {"living": ("whole",), "whole": ("object",), "object": ("physical",), "physical": ("entity",)}
NOUNS = [f"noun{letter}" for letter in "abcdefghijklmnopqrstuvwxyz"]


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the files by 26 kinds of animals, and write down which files are asked for."""
    english: dict[str, tuple[Meaning, ...]] = {
        noun: (Meaning(concept=noun, count=1), Meaning(concept="other", count=0)) for noun in NOUNS
    }
    english |= {"animal": (Meaning(concept="animal", count=9),)}
    broader = TOP | {"animal": ("living",), "other": ("animal",)} | dict.fromkeys(NOUNS, ("animal",))
    dutch = {f"{noun}ö": (Meaning(concept=noun, count=0),) for noun in NOUNS}
    wordnets = {"wordnet-en": Wordnet(nouns=english, broader=broader), "wordnet-nl": Wordnet(nouns=dutch, broader={})}
    links = {noun: frozenset({f"{noun}é"}) for noun in NOUNS}
    monkeypatch.setattr(module, "read_wordnet", lambda path: wordnets[path.name])
    monkeypatch.setattr(module, "read_translations", lambda *_, **__: links)
    return []


def ask(asked: list[str], settings: RealWordSettings) -> dict[str, tuple[Example, ...]]:
    """Return the training examples of every task."""

    def file(name: str) -> Path:
        asked.append(name)
        return Path(name)

    made = build_word_pairs({"words": settings}, file=file)
    return {name: pairs.splits["train"] for name, pairs in made.items()}


def written(example: Example) -> str:
    """The text of both words."""
    return "".join(placed.token.value for placed in example.input.tokens if placed.token.key == "character")


def settings(**changes: object) -> RealWordSettings:
    """Both sources and one task, unless told otherwise."""
    usual: dict[str, object] = {
        "relation": "translation",
        "metric": "accuracy",
        "nouns": 27,
        "meaning": "most common",
        "dutch_from": ("conceptnet", "wordnet"),
        "at_most": 5,
    }
    return RealWordSettings(kind="real words", **{**usual, **changes})  # ty: ignore[invalid-argument-type]


def test_the_order_of_the_sources_matters(asked: list[str]) -> None:
    """The first one has a word for everything here, so the second adds nothing."""
    first = ask(asked, settings())["words"]
    other = ask(asked, settings(dutch_from=("wordnet",)))["words"]
    assert all("é" in written(example) and "ö" not in written(example) for example in first)
    assert all("ö" in written(example) and "é" not in written(example) for example in other)
    assert sum(example.answers() == [YES] for example in first) == 5


def test_only_the_files_that_are_needed_are_read(asked: list[str]) -> None:
    """ConceptNet is a large download."""
    ask(asked, settings(dutch_from=("wordnet",)))
    assert asked == ["wordnet-en", "wordnet-nl"]


def test_nouns_with_several_meanings_can_be_left_out(asked: list[str]) -> None:
    """Then only "animal" is left, and there is nothing to ask."""
    made = build_word_pairs({"is a": settings(meaning="only", relation="is a")}, file=Path)
    assert made["is a"].splits == {}
    assert not asked


@pytest.mark.spec("LEXICON-7")
def test_words_that_were_left_out_are_reported(asked: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """A Dutch word that is written like another English noun. The report is recorded with the run."""
    monkeypatch.setattr(module, "read_translations", lambda *_, **__: {"nouna": frozenset({"nounb"})})
    made = build_word_pairs({"is a": settings(relation="is a")}, file=Path)
    assert made["is a"].report().endswith("words left out: 1")
    assert not asked


def test_tasks_about_the_same_words_read_them_once(asked: list[str]) -> None:
    """The sources are large. Another number of pairs is still about the same words."""

    def file(name: str) -> Path:
        asked.append(name)
        return Path(name)

    tasks = {"one": settings(), "two": settings(relation="is a", at_most=3), "three": settings(meaning="only")}
    assert set(build_word_pairs(tasks, file=file)) == {"one", "two", "three"}
    assert asked.count("wordnet-en") == 2


def test_only_the_files_that_ask_for_it_are_shuffled(tiny_features: FeatureSettings, tmp_path: Path) -> None:
    """A file of one's own, next to one that CASPr comes with."""
    own = tmp_path / "own.toml"
    own.write_text('"fruit:apple" = ["color:red"]\n"fruit:banana" = ["color:yellow"]\n', encoding="utf-8")

    def told(*, shuffled: bool) -> list[str]:
        files = {"characters": FileSettings(), "fruit": FileSettings(path=str(own), shuffled=shuffled)}
        known = build_features(replace(tiny_features, files=files), seed=0)
        return [str(known.features(Token(name))[0].feature.token) for name in ("character:a", "fruit:apple")]

    assert told(shuffled=False) == ["symbol:letter", "color:red"]
    assert told(shuffled=True) == ["symbol:letter", "color:yellow"]


@pytest.mark.spec("CONFIG-22")
def test_a_form_is_asked_for_every_combination() -> None:
    """Two tenses and two persons are four texts."""
    settings = TextSettings(
        kind="text",
        data="words",
        concept="form",
        metric="accuracy",
        producer=OneAtATimeSettings(kind="one at a time"),
        expects=("word_class:verb",),
        combine=(("tense:present", "tense:past"), ("person:first", "person:third")),
    )
    asked = {frozenset(map(str, task.expects)) for task in build_annotator(settings).tasks}
    assert asked == {
        frozenset({"word_class:verb", tense, person})
        for tense in ("tense:present", "tense:past")
        for person in ("person:first", "person:third")
    }


@pytest.mark.spec("CONFIG-29")
@pytest.mark.parametrize(
    ("settings", "producer"),
    [
        (OneAtATimeSettings(kind="one at a time"), OneAtATime()),
        (AllAtOnceSettings(kind="all at once", spare=2), AllAtOnce(spare=2)),
        (InRoundsSettings(kind="in rounds", spare=2), InRounds(spare=2)),
    ],
)
def test_a_text_can_be_written_in_three_ways(settings: OneProducer, producer: Producer) -> None:
    """The annotator of the task gets the one that the settings name."""
    task = TextSettings(kind="text", data="words", concept="form", metric="accuracy", producer=settings)
    assert build_annotator(task).producer == producer
