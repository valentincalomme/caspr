"""Tests of the steps that make labels from the text itself."""

from collections import Counter
from collections.abc import Sequence
from random import Random

import pytest

from caspr.core.requests import Example, Rank
from caspr.core.tokens import Token
from caspr.data.prepare import (
    CHANGES,
    ChangeText,
    Draw,
    HideCharacters,
    HideWord,
    RemoveSpaces,
    ShuffleSegments,
    each_text,
)
from caspr.data.records import At, Choice, Label, Origin, Record, Segment, Text
from caspr.data.segments import HIDDEN
from caspr.data.tasks import Annotator, Prepare, RenewedExamples, Task, make_examples

ORIGIN = Origin(source="made up", position=1)
TEXTS = [f"the {who} {does} in the {where}" for who in ("dog", "cat") for does in ("sits", "eats") for where in "abcde"]
SPACES = {"character": tuple("abcdefghijklmnopqrstuvwxyz ")}
YES, NO = Token(answer="yes"), Token(answer="no")
YES_OR_NO = Task(concept="asked", answer=Choice, candidates=("yes", "no"), space="answer")


def steps() -> dict[str, tuple[Prepare, Task]]:
    """Every step for a single text, with a task that asks for the label that it adds."""
    at_places = Task(concept="asked", answer=Choice, asked_of="stretch", candidates=("yes", "no"), space="answer")
    hidden = Task(concept="asked", answer=Text, asked_of="stretch")
    return {
        **{name: (ChangeText(concept="asked", change=change), YES_OR_NO) for name, change in CHANGES.items()},
        "hidden characters": (HideCharacters(concept="asked", share=0.2), hidden),
        "hidden word": (HideWord(concept="asked"), hidden),
        "space": (RemoveSpaces(concept="asked"), at_places),
    }


def record(*texts: str, labels: tuple[Label, ...] = ()) -> Record:
    """A record with these segments."""
    return Record(origin=ORIGIN, segments=tuple(Segment(name="text", text=one) for one in texts), labels=labels)


def annotator(name: str) -> Annotator:
    """What asks about this step."""
    prepare, task = steps()[name]
    return Annotator(tasks=(task,), prepare=prepare)


def make(name: str, texts: Sequence[str] = TEXTS, seed: int = 0) -> list[Example]:
    """The examples of these texts."""
    return make_examples(annotator(name), [record(text) for text in texts], spaces=SPACES, seed=str(seed))


def shown(example: Example) -> str:
    """What the model reads, with an underscore for a placeholder."""
    placed = [one.token for one in example.input.tokens if one.token.key in {"character", "placeholder"}]
    return "".join("_" if token == HIDDEN else token.value for token in placed)


@pytest.mark.spec("PREPARE-1")
def test_every_text_is_used_once() -> None:
    """A text that occurs twice gives nothing more. What is about one text stays with it, and what is about both not."""
    labels = (
        Label("entailment", Choice("yes")),
        Label("language", Choice("dutch"), At(1)),
        Label("entity", Choice("animal"), At(1, 2, 5)),
    )
    pair, other = record("a dog", "a hond", labels=labels), record("a dog", "a cat")
    found = each_text([pair, other])
    assert [one.segments[0].text for one in found] == ["a dog", "a hond", "a cat"]
    assert found[0].labels == ()
    assert found[1].labels == (
        Label("language", Choice("dutch"), At(0)),
        Label("entity", Choice("animal"), At(0, 2, 5)),
    )
    alone = record("a dog", labels=(Label("topic", Choice("pets")),))
    assert each_text([alone])[0].labels == alone.labels


@pytest.mark.spec("TASKS-3")
@pytest.mark.parametrize("name", steps())
def test_the_same_seed_gives_the_same_examples(name: str) -> None:
    """And another seed gives others."""
    assert make(name) == make(name)
    assert make(name) != make(name, seed=1)


@pytest.mark.spec("PREPARE-2")
@pytest.mark.parametrize("name", CHANGES)
def test_about_half_of_the_texts_are_changed(name: str) -> None:
    """The answer says whether it was. An unchanged text is one of the originals."""
    many = [f"{text}{number}" for number in range(10) for text in TEXTS]
    made = make(name, many)
    answers = Counter(answer for example in made for answer in example.answers())
    assert 0.35 * len(made) < answers[YES] < 0.65 * len(made)
    assert all(shown(example) in many for example in made if example.answers() == [NO])
    assert sum(shown(example) in many for example in made if example.answers() == [YES]) < 0.1 * len(made)


@pytest.mark.spec("PREPARE-2")
def test_what_every_change_does() -> None:
    """Shown on one text."""
    text, others = "the dog eats", ["the dog eats", "a cat sat"]

    def others_by(seed: int) -> Draw:
        rng = Random(seed)  # noqa: S311, not about secrets
        return lambda: rng.choice(others)

    seeds = [Random(seed) for seed in range(200)]  # noqa: S311, not about secrets
    changed = {
        name: [change(text, others_by(number), rng) for number, rng in enumerate(seeds)]
        for name, change in CHANGES.items()
    }
    assert {"".join(sorted(one)) for one in changed["shuffled characters"]} == {"".join(sorted(text))}
    assert {" ".join(sorted(one.split())) for one in changed["shuffled words"]} == {"dog eats the"}
    assert {tuple("".join(sorted(word)) for word in one.split()) for one in changed["shuffled in words"]} == {
        ("eht", "dgo", "aest")
    }
    assert set(changed["reversed characters"]) == {"stae god eht"}
    assert set(changed["reversed in words"]) == {"eht god stae"}
    assert {len(one) for one in changed["random characters"]} == {len(text)}
    assert set("".join(changed["random characters"])) == set("".join(others))
    assert {word for one in changed["random words"] for word in one.split()} == {
        "the",
        "dog",
        "eats",
        "a",
        "cat",
        "sat",
    }
    assert {len(one.split()) for one in changed["random words"]} == {3}
    assert {len(one) for one in changed["typo"]} == {11, 12, 13}
    assert set(changed["dropped word"]) == {"dog eats", "the eats", "the dog"}


@pytest.mark.spec("PREPARE-2")
def test_a_text_that_can_not_be_changed_is_not_used() -> None:
    """Asking whether it was would have no right answer."""
    assert make("shuffled words", ["hello"]) == []
    assert make("dropped word", ["hello"]) == []
    assert make("reversed characters", ["level"]) == []


@pytest.mark.spec("PREPARE-3")
def test_a_share_of_the_characters_is_hidden() -> None:
    """Two of ten in one example, and at least one of a short text."""
    [example] = make("hidden characters", ["abcdefghij"])
    assert shown(example).count("_") == 2
    for target, answer in zip(example.targets, example.answers(), strict=True):
        assert shown(example)[target.task.start] == "_"
        assert answer.value == "abcdefghij"[target.task.start]
    [short] = make("hidden characters", ["ab"])
    assert shown(short).count("_") == 1


@pytest.mark.spec("PREPARE-4")
def test_a_whole_word_is_hidden() -> None:
    """The answers are its characters. A single word has no context left, so it isn't used."""
    [example] = make("hidden word", ["the dog runs"])
    word = "".join(answer.value for answer in example.answers())
    assert word in {"the", "dog", "runs"}
    assert shown(example) == "the dog runs".replace(word, "_" * len(word))
    assert make("hidden word", ["hello"]) == []


@pytest.mark.spec("PREPARE-5")
def test_missing_spaces_are_asked_about() -> None:
    """Both places with a space, and two without."""
    [example] = make("space", ["the dog runs"])
    assert shown(example) == "thedogruns"
    asked = list(zip(example.targets, example.answers(), strict=True))
    assert {target.task.start for target, answer in asked if answer == YES} == {2, 5}
    assert sum(answer == NO for _, answer in asked) == 2
    [short] = make("space", ["a b c"])
    assert len(short.targets) == 2
    assert make("space", ["hello"]) == []


@pytest.mark.spec("PREPARE-6")
def test_segments_are_put_in_another_order() -> None:
    """The labels move along, and the ranks say what the order was."""
    story = record("Tom comes home.", "He eats.", "He sleeps.", labels=(Label("tired", Choice("no"), At(1)),))
    step, orders = ShuffleSegments(concept="order"), set()
    for seed in range(50):
        made = step(story, [], rng=Random(seed))  # noqa: S311, not about secrets
        ranks = {label.at: label.answer for label in made.about("order")}
        for place, segment in enumerate(made.segments):
            assert ranks[At(place)] == Rank(story.segments.index(segment) + 1)
        [tired] = made.about("tired")
        assert tired.at is not None
        assert made.segments[tired.at.segment].text == "He eats."
        orders.add(made.segments)
    assert len(orders) == 6
    assert step.adds == {"order"}
    assert not step.fits(record("One sentence."))
    assert step.fits(story)


@pytest.mark.spec("PREPARE-7")
@pytest.mark.parametrize("name", ["shuffled words", "space"])
def test_labels_about_a_stretch_do_not_survive_a_changed_text(name: str) -> None:
    """The characters have moved. What is about all of the text stays."""
    everywhere, whole = Label("language", Choice("english")), Label("topic", Choice("pets"), At(0))
    entity = Label("entity", Choice("animal"), At(0, 4, 7))
    prepare, _ = steps()[name]
    about = record("the dog runs", labels=(everywhere, whole, entity))
    made = prepare(about, [about], rng=Random(0))  # noqa: S311, not about secrets
    assert made.labels[:2] == (everywhere, whole)
    assert made.about("entity") == ()


@pytest.mark.spec("TASKS-3", "TASKS-11")
@pytest.mark.parametrize("name", steps())
def test_every_round_has_other_examples_about_the_same_texts(name: str) -> None:
    """The first round has those that are made without rounds. A round can be made again."""
    records = [record(text) for text in TEXTS]
    renewed = RenewedExamples(annotator(name), records, spaces=SPACES, seed="0")

    def in_round(number: int) -> list[Example]:
        example = renewed.in_round(number)
        return [example(position) for position in range(len(renewed))]

    assert in_round(0) == make(name)
    assert in_round(1) == in_round(1)
    assert len({tuple(map(repr, in_round(number))) for number in range(4)}) == 4


@pytest.mark.spec("TASKS-11")
def test_a_position_is_about_the_same_text_in_every_round() -> None:
    """Whatever is hidden in it."""
    texts = ["aaaaaaaaaa", "bbbbbbbbbbbbbbb"]
    renewed = RenewedExamples(annotator("hidden characters"), [record(one) for one in texts], spaces=SPACES, seed="0")
    for number in range(5):
        example = renewed.in_round(number)
        answers = ["".join(one.value for one in example(position).answers()) for position in range(len(renewed))]
        assert answers == ["aa", "bbb"]


def test_what_a_step_adds_is_not_needed_from_the_data() -> None:
    """And only a step makes examples vary."""
    prepared = Annotator(tasks=(YES_OR_NO,), known=("language",), prepare=steps()["typo"][0])
    assert prepared.needs == {"language"}
    assert prepared.varies
    plain = Annotator(tasks=(YES_OR_NO,), known=("language",))
    assert plain.needs == {"language", "asked"}
    assert not plain.varies
