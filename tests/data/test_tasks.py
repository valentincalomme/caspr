"""Tests of turning items into examples, for supervised and self-supervised tasks."""

from collections import Counter
from collections.abc import Sequence
from random import Random

import pytest

from caspr.core.requests import Example, Request
from caspr.core.tokens import Token
from caspr.data.items import Item, Label, Origin
from caspr.data.segments import Segment, SegmentInput
from caspr.data.self_supervised import CHANGES, HIDDEN, ChangedOrNot, Draw, HiddenCharacter, MissingSpace, SameText
from caspr.data.tasks import END, NO, YES, AskLabel, Produce, RenewedExamples, Task, make_examples

ORIGIN = Origin(source="made up", item="1", line=1, language="en")
TASK, WORD, PLURAL = Token(task="some_task"), Token(segment="word"), Token(segment="plural")
TEXTS = [f"the {who} {does} in the {where}" for who in ("dog", "cat") for does in ("sits", "eats") for where in "abcde"]
LETTERS = tuple(Token(character=letter) for letter in "abcdefghijklmnopqrstuvwxyz ")
SELF_SUPERVISED: dict[str, Task] = {
    **{name: ChangedOrNot(task=TASK, change=change) for name, change in CHANGES.items()},
    "hidden": HiddenCharacter(task=TASK, candidates=LETTERS, share=0.2),
    "space": MissingSpace(task=TASK),
    "halves": SameText(task=TASK),
}


def item(*texts: str, labels: tuple[Label, ...] = ()) -> Item:
    """An item with these segments."""
    tokens = (WORD, PLURAL)
    segments = tuple(Segment(token=token, text=text) for token, text in zip(tokens, texts, strict=False))
    return Item(origin=ORIGIN, segments=segments, labels=labels)


def make(task: Task, texts: Sequence[str] = TEXTS, seed: int = 0) -> list[Example]:
    """The examples of these texts."""
    return make_examples(task, [item(text) for text in texts], seed=str(seed))


def shown(example: Example) -> str:
    """What the model reads, with an underscore for a placeholder."""
    placed = [one.token for one in example.request.input.tokens if one.token.key in {"character", "placeholder"}]
    return "".join("_" if token == HIDDEN else token.value for token in placed)


@pytest.mark.spec("TASKS-4")
def test_a_label_is_asked_about_where_it_is() -> None:
    """One about all of the text, two about words, and an item without any."""
    intent = Label(field="intent", value=Token(intent="set_alarm"))
    slots = [
        Label(field="slot", value=Token(slot=name), start=start, end=end)
        for name, start, end in (("who", 5, 7), ("when", 11, 15))
    ]
    items = [item("wake me at nine", labels=(intent, *slots)), item("hello")]

    def ask(field: str, *values: str) -> list[tuple[str, int, int]]:
        candidates = tuple(Token(**{field: value}) for value in values)
        task = AskLabel(task=TASK, field=field, candidates=candidates, build=SegmentInput())
        made = make_examples(task, items, seed="0")
        return [(one.answer.value, one.request.task.start, one.request.task.end) for one in made]

    assert ask("intent", "set_alarm", "greet") == [("set_alarm", 0, 15)]
    assert ask("slot", "who", "when") == [("who", 5, 7), ("when", 11, 15)]


@pytest.mark.spec("TASKS-5")
def test_a_text_is_produced_one_character_at_a_time() -> None:
    """Every example sees the right characters before it. The task stands behind the text."""
    produce = Produce(task=TASK, source=WORD, target=PLURAL, characters=LETTERS, build=SegmentInput())
    made = make_examples(produce, [item("cat", "cats"), item("dog")], seed="0")
    assert [(shown(one), one.answer) for one in made] == [
        ("cat", Token(character="c")),
        ("catc", Token(character="a")),
        ("catca", Token(character="t")),
        ("catcat", Token(character="s")),
        ("catcats", END),
    ]
    assert [(one.request.task.start, one.request.task.end) for one in made] == [(n, n + 1) for n in range(3, 8)]


@pytest.mark.spec("TASKS-5")
def test_a_written_text_continues_what_was_written_before() -> None:
    """With a made-up model that copies the word and adds an s. One text is cut off."""
    produce = Produce(task=TASK, source=WORD, target=PLURAL, characters=LETTERS, build=SegmentInput())

    def answer(requests: Sequence[Request]) -> list[Token]:
        given = []
        for request in requests:
            texts = {one.token: one for one in request.input.tokens if one.token in {WORD, PLURAL}}
            characters = [one.token for one in request.input.tokens if one.token.key == "character"]
            word = [*characters[: texts[WORD].end], Token(character="s"), END]
            given.append(word[len(characters) - texts[WORD].end])
        return given

    assert produce.write(["cat", "a", "elephant"], answer=answer, at_most=5) == ["cats", "as", "eleph"]


@pytest.mark.spec("TASKS-3", "TASKS-6")
@pytest.mark.parametrize("name", SELF_SUPERVISED)
def test_every_text_is_used_once(name: str) -> None:
    """A text that occurs twice gives nothing more. The same random numbers give the same examples."""
    task = SELF_SUPERVISED[name]
    assert make(task) == make(task, [*TEXTS, *TEXTS]) == make(task)


@pytest.mark.spec("TASKS-7")
@pytest.mark.parametrize("name", CHANGES)
def test_about_half_of_the_texts_are_changed(name: str) -> None:
    """The answer says whether it was. An unchanged text is one of the originals."""
    many = [f"{text}{number}" for number in range(10) for text in TEXTS]
    made = make(SELF_SUPERVISED[name], many)
    answers = Counter(example.answer for example in made)
    assert 0.35 * len(made) < answers[YES] < 0.65 * len(made)
    assert all(shown(example) in many for example in made if example.answer == NO)
    assert sum(shown(example) in many for example in made if example.answer == YES) < 0.1 * len(made)


@pytest.mark.spec("TASKS-7")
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


@pytest.mark.spec("TASKS-7")
def test_a_text_that_can_not_be_changed_is_not_used() -> None:
    """Asking whether it was would have no right answer."""
    assert make(SELF_SUPERVISED["shuffled words"], ["hello"]) == []
    assert make(SELF_SUPERVISED["dropped word"], ["hello"]) == []
    assert make(SELF_SUPERVISED["reversed characters"], ["level"]) == []


@pytest.mark.spec("TASKS-8")
def test_hidden_characters_are_asked_for_one_by_one() -> None:
    """Two of ten, and both stay hidden in both examples. A short text still has one."""
    one, other = make(SELF_SUPERVISED["hidden"], ["abcdefghij"])
    assert one.request.input == other.request.input
    assert shown(one).count("_") == 2
    for example in (one, other):
        assert shown(example)[example.request.task.start] == "_"
        assert example.answer.value == "abcdefghij"[example.request.task.start]
    assert len(make(SELF_SUPERVISED["hidden"], ["ab"])) == 1


@pytest.mark.spec("TASKS-9")
def test_missing_spaces_are_asked_about() -> None:
    """Both places with a space, and two without."""
    made = make(SELF_SUPERVISED["space"], ["the dog runs"])
    assert {shown(example) for example in made} == {"thedogruns"}
    assert {example.request.task.start for example in made if example.answer == YES} == {2, 5}
    assert sum(example.answer == NO for example in made) == 2
    assert len(make(SELF_SUPERVISED["space"], ["a b c"])) == 2
    assert make(SELF_SUPERVISED["space"], ["hello"]) == []


@pytest.mark.spec("TASKS-10")
def test_halves_of_one_text_or_of_two() -> None:
    """The first half is always the start of a text. A single word has no halves."""
    texts = [f"start{number} end{number}" for number in range(40)]
    made = make(SELF_SUPERVISED["halves"], texts)
    for example in made:
        first, second = shown(example).removeprefix("start").split("end")
        assert (first == second) == (example.answer == YES)
    assert 10 < sum(example.answer == YES for example in made) < 30
    assert [example.answer for example in make(SELF_SUPERVISED["halves"], ["hello", "one text"])] == [YES]


@pytest.mark.spec("TASKS-3", "TASKS-11")
@pytest.mark.parametrize("name", SELF_SUPERVISED)
def test_every_round_has_other_examples_about_the_same_texts(name: str) -> None:
    """The first round has those that are made without rounds. A round can be made again."""
    task, items = SELF_SUPERVISED[name], [item(text) for text in TEXTS]
    renewed = RenewedExamples(task, items, seed="0")

    def in_round(number: int) -> list[Example]:
        example = renewed.in_round(number)
        return [example(position) for position in range(len(renewed))]

    assert in_round(0) == make_examples(task, items, seed="0")
    assert in_round(1) == in_round(1)
    assert len({tuple(map(repr, in_round(number))) for number in range(4)}) == 4


@pytest.mark.spec("TASKS-11")
def test_a_position_is_about_the_same_text_in_every_round() -> None:
    """The nth hidden character of a text stays the nth one of that text."""
    texts = ["aaaaaaaaaa", "bbbbbbbbbbbbbbb"]
    renewed = RenewedExamples(SELF_SUPERVISED["hidden"], [item(text) for text in texts], seed="0")
    for number in range(5):
        example = renewed.in_round(number)
        assert [example(position).answer.value for position in range(len(renewed))] == list("aabbb")


def test_supervised_tasks_do_not_vary() -> None:
    """Making them again would give the same."""
    label = AskLabel(task=TASK, field="intent", candidates=(YES, NO), build=SegmentInput())
    produce = Produce(task=TASK, source=WORD, target=PLURAL, characters=LETTERS, build=SegmentInput())
    supervised: list[Task] = [label, produce]
    assert not any(task.varies for task in supervised)
    assert all(task.varies for task in SELF_SUPERVISED.values())
