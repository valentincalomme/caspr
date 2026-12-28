"""Tests for placeholders and templates."""

import random
from collections.abc import Sequence
from statistics import mean

import pytest

from caspr.core.requests import Input
from caspr.core.tokens import Token
from caspr.data.placeholders import (
    Generic,
    Put,
    Removed,
    Replaced,
    Substitute,
    Typed,
    Words,
    placeholders,
    stretches,
    template,
)
from caspr.data.records import At, Choice, Label, Origin, Placeholder, Record, Segment, Text
from caspr.data.segments import SPAN
from caspr.data.tasks import Annotator, RenewedExamples, Task, make_examples

ANIMAL = SPAN.feature("means", concept="animal")
DAY, NAME = SPAN.has_property(slot="day"), SPAN.has_property(slot="name")
SPACES = {"intent": ("call", "wake"), "slot": ("day", "name")}
INTENT = Task(concept="intent", answer=Choice)
SLOT = Task(concept="slot", answer=Choice, asked_of="word", otherwise="none")


def record(marked: str, *labels: Label, concept: str = "slot") -> Record:
    """Read "call <mary|name>", where every stretch between these signs has a label."""
    text = ""
    for number, part in enumerate(marked.replace(">", "<").split("<")):
        own, _, value = part.partition("|")
        if number % 2:
            labels = (*labels, Label(concept, Choice(value), At(0, len(text), len(text) + len(own))))
        text += own
    return Record(
        origin=Origin(source="made up", position=0), segments=(Segment(name="request", text=text),), labels=labels
    )


WORDS = Words.labeled([record("<mary|name> <friday|day>"), record("<bo|name> <bo|name>")], "slot")
CALL = record("call <mary|name> on <friday|day> please", Label("intent", Choice("call")))


def numbers(seed: int) -> random.Random:
    """Return random numbers that are the same every time."""
    return random.Random(seed)  # noqa: S311, not about secrets


def change(one: Record, put: Put, *, share: float = 1, seed: int = 0) -> Record:
    """Replace the slots of a record."""
    step = Substitute(find=stretches("slot"), put=put, share=share)
    return step(one, (), rng=numbers(seed))


def marked(one: Record) -> str:
    """Write a text with its labels, as `record` reads it, and with a line for a placeholder."""
    text = list(one.segments[0].text)
    for own in one.segments[0].placeholders:
        text[own.start : own.end] = "_" * (own.end - own.start)
    for label in sorted(one.about("slot"), key=lambda label: -(label.at.start or 0) if label.at else 0):
        if label.at is not None and isinstance(label.answer, Choice):
            text[label.at.end : label.at.end] = f"|{label.answer.value}>"
            text[label.at.start : label.at.start] = "<"
    return "".join(text)


def shown(one: Record, *tasks: Task) -> Input:
    """Return what the model sees."""
    [example] = make_examples(Annotator(tasks=tasks), [one], spaces=SPACES, seed="")
    return example.input


def words_in(text: Input) -> list[Token]:
    """Return the spans on words, which are all placeholders here."""
    return [placed.token for placed in text.tokens if placed.token.key == SPAN.key and placed.token.value == SPAN.value]


@pytest.mark.spec("PLACEHOLDERS-1", "PLACEHOLDERS-2")
def test_a_placeholder_is_one_token_without_characters() -> None:
    """The characters around it are the same, and go on where it ends."""
    text = shown(change(CALL, Typed(words=WORDS)), INTENT)
    characters = [(placed.start, placed.token.value) for placed in text.tokens if placed.token.key == "character"]
    [name, day] = [placed for placed in text.tokens if placed.token in {NAME, DAY}]
    assert (name.token, day.token) == (NAME, DAY)
    assert name.start == len("call ")
    assert name.end - name.start in {len("mary"), len("bo")}
    assert day.start == name.end + len(" on ")
    assert day.end - day.start == len("friday")
    assert "".join(character for _, character in characters) == "call  on  please"
    assert [start for start, _ in characters] == [
        *range(name.start),
        *range(name.end, day.start),
        *range(day.end, text.length),
    ]


@pytest.mark.spec("PLACEHOLDERS-2")
def test_a_task_about_every_word_is_asked_of_a_placeholder_once() -> None:
    """One question for two words that became one placeholder, and it covers all of it."""
    one = change(record("call <mary ann|name>."), Generic(words=WORDS))
    [placed] = one.segments[0].placeholders
    [example] = make_examples(Annotator(tasks=(SLOT,)), [one], spaces=SPACES, seed="")
    asked = [(target.task.start, target.task.end) for target in example.targets]
    assert asked == [(0, 4), (placed.start, placed.end), (placed.end, placed.end + 1)]
    assert [answer.value for answer in example.answers()] == ["none", "name", "none"]


@pytest.mark.spec("PLACEHOLDERS-3")
@pytest.mark.parametrize(
    ("task", "seen"),
    [
        (INTENT, [NAME, DAY]),
        (SLOT, [SPAN, SPAN]),
        (Task(concept="intent", answer=Choice, given_away_by=frozenset({"slot"})), [SPAN, SPAN]),
        (Task(concept="intent", answer=Choice, candidates=("call", "wake"), space="slot"), [SPAN, SPAN]),
    ],
)
def test_a_type_that_is_the_answer_is_hidden(task: Task, seen: list[Token]) -> None:
    """Also if the answer has another name than the label, or if the type only gives it away."""
    assert words_in(shown(change(CALL, Typed(words=WORDS)), task)) == seen


@pytest.mark.spec("PLACEHOLDERS-3", "PLACEHOLDERS-9")
def test_the_length_does_not_tell_a_hidden_type() -> None:
    """A day has six characters here, and a placeholder for one can be shorter if nobody may know that it is a day."""

    def lengths(put: Put) -> set[int]:
        made = (put(DAY, rng=numbers(seed)) for seed in range(50))
        return {one.end for one in made if isinstance(one, Placeholder)}

    assert lengths(Typed(words=WORDS)) == {6}
    assert lengths(Typed(words=WORDS, hidden=frozenset({"slot"}))) == lengths(Generic(words=WORDS)) == {2, 4, 6}


@pytest.mark.spec("PLACEHOLDERS-3")
def test_a_type_is_hidden_wherever_a_placeholder_says_it() -> None:
    """As one of more features, and as a feature of a feature."""
    dog = Token(concept="dog").is_a("concept:animal").has_property("slot:name")
    one = Placeholder(token=SPAN.feature("means", dog).has_property("slot:name"), start=0, end=1)
    text = Record(
        origin=Origin(source="made up", position=0),
        segments=(Segment(name="request", text="  barks", placeholders=(one,)),),
        labels=(Label("slot", Choice("name"), At(0, 0, 1)),),
    )
    assert words_in(shown(text, SLOT)) == [SPAN.feature("means", Token(concept="dog").is_a("concept:animal"))]


@pytest.mark.spec("PLACEHOLDERS-4")
@pytest.mark.parametrize(
    ("put", "text", "said"),
    [
        (Typed(words=Words({NAME: ["bo"], DAY: ["monday"]})), "call __ on ______ please", [NAME, DAY]),
        (Generic(words=Words({NAME: ["bo"]})), "call __ on __ please", [SPAN, SPAN]),
        (Removed(), "call on please", []),
        (Replaced(words=Words({NAME: ["bo"], DAY: ["monday"]})), "call bo on monday please", []),
    ],
)
def test_words_are_replaced_in_four_ways(put: Put, text: str, said: list[Token]) -> None:
    """Nothing else changes in the text."""
    changed = change(CALL, put)
    assert marked(Record(origin=changed.origin, segments=changed.segments)) == text
    assert [one.token for one in changed.segments[0].placeholders] == said


@pytest.mark.spec("PLACEHOLDERS-4")
@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("<mary|name> calls", "calls"),
        ("call <mary|name>", "call"),
        ("call <mary|name> <friday|day>", "call"),
        ("<friday|day> <mary|name> calls", "calls"),
        ("call <mary|name>.", "call ."),
        ("un<friday|day>ly", "unly"),
        (" two  spaces <friday|day> stay ", " two  spaces stay "),
    ],
)
def test_no_space_shows_that_something_was_removed(before: str, after: str) -> None:
    """One of the two spaces around it goes as well. Spaces that were double already stay."""
    assert change(record(before), Removed()).segments[0].text == after


@pytest.mark.spec("PLACEHOLDERS-5")
def test_labels_move_along() -> None:
    """A label stays on its own words, whatever the length of what came before them."""
    words = Words({NAME: ["elizabeth"], DAY: ["friday"]})
    assert marked(change(CALL, Replaced(words=words))) == "call <elizabeth|name> on <friday|day> please"
    assert marked(change(CALL, Typed(words=words))) == "call <_________|name> on <______|day> please"


@pytest.mark.spec("PLACEHOLDERS-5")
def test_labels_about_more_or_less_than_the_replaced_words_move_along() -> None:
    """A label about more words is about what is left of them, and one about the whole text stays as it is."""
    kept = (
        Label("intent", Choice("call")),
        Label("tone", Choice("kind"), At(0)),
        Label("verb", Choice("yes"), At(0, 0, 4)),
        Label("phrase", Choice("when"), At(0, 10, 19)),  # on friday
        Label("sentence", Choice("whole"), At(0, 0, 26)),
        Label("ending", Text("please"), At(0, 20, 26)),
    )
    changed = change(record("call <mary|name> on <friday|day> please", *kept), Removed())
    assert changed.segments[0].text == "call on please"
    assert changed.labels[:2] == kept[:2]
    found = {
        label.concept: changed.segments[0].text[label.at.start : label.at.end]
        for label in changed.labels[2:]
        if label.at
    }
    assert found == {"verb": "call", "phrase": "on ", "sentence": "call on please", "ending": "please"}


@pytest.mark.spec("PLACEHOLDERS-5")
def test_a_label_that_is_cut_is_dropped() -> None:
    """It says something about words that are not all there. One about more than the replaced words stays."""
    one = record(
        "call <new york|name> now", Label("cut", Choice("yes"), At(0, 0, 8)), Label("cut", Choice("yes"), At(0, 9, 17))
    )
    assert [label.concept for label in change(one, Typed(words=WORDS)).labels] == ["slot"]


@pytest.mark.spec("PLACEHOLDERS-5")
def test_of_two_stretches_that_overlap_the_first_and_longest_is_replaced() -> None:
    """The bank of america is one name, and not a bank with a country in it."""
    text = "the bank of america called"
    labels = [
        Label("slot", Choice(name), At(0, *at)) for name, at in (("day", (12, 19)), ("day", (4, 8)), ("name", (4, 19)))
    ]
    one = record(text, *labels)
    assert marked(change(one, Replaced(words=Words({NAME: ["bo"]})))) == "the <bo|name> called"


@pytest.mark.spec("PLACEHOLDERS-4")
def test_only_labels_with_a_stretch_say_what_is_replaced() -> None:
    """Not one about the whole record or a whole text, and not one whose answer is a text."""
    others = (Label("slot", Choice("day")), Label("slot", Choice("day"), At(0)), Label("slot", Text("x"), At(0, 0, 4)))
    assert change(record("call <mary|name>", *others), Removed()).segments[0].text == "call"


@pytest.mark.spec("PLACEHOLDERS-6")
@pytest.mark.parametrize("put", [Typed(words=WORDS), Generic(words=WORDS), Replaced(words=WORDS)])
def test_the_same_word_gets_the_same_replacement(put: Put) -> None:
    """Also if only a share of the words is replaced, and in both texts of a pair."""
    texts = ("mary and bo", "mary or bo")
    labels = [Label("slot", Choice("name"), At(number, *at)) for number in range(2) for at in ((0, 4),)]
    labels += [Label("slot", Choice("name"), At(0, 9, 11)), Label("slot", Choice("name"), At(1, 8, 10))]
    pair = Record(
        origin=Origin(source="made up", position=0),
        segments=tuple(Segment(name="text", text=text) for text in texts),
        labels=tuple(labels),
    )
    made = [change(pair, put, share=0.5, seed=seed) for seed in range(20)]
    for one in made:
        first, second = (segment.text.split(word) for segment, word in zip(one.segments, ("and", "or"), strict=True))
        assert first == second
        assert [own.token for own in one.segments[0].placeholders] == [
            own.token for own in one.segments[1].placeholders
        ]
    assert len({one.segments[0] for one in made}) > 1


@pytest.mark.spec("PLACEHOLDERS-7")
def test_a_share_of_the_words_is_replaced() -> None:
    """The others stay as they were, and every round replaces others."""
    annotator = Annotator(
        tasks=(INTENT,), prepare=Substitute(find=stretches("slot"), put=Typed(words=WORDS), share=0.8)
    )
    examples = RenewedExamples(annotator, [CALL] * 50, spaces=SPACES, seed="0")
    rounds = [[words_in(examples.in_round(number)(place).input) for place in range(50)] for number in range(20)]
    assert mean(len(own) for one in rounds for own in one) == pytest.approx(2 * 0.8, abs=0.1)
    assert rounds[0] != rounds[1]
    for share in (0, 1.1):
        with pytest.raises(ValueError, match="share has to be above 0 and at most 1"):
            Substitute(find=stretches("slot"), put=Removed(), share=share)


@pytest.mark.spec("PLACEHOLDERS-8")
def test_a_text_of_which_nothing_is_left_is_not_used() -> None:
    """That only happens if words are removed."""
    records = [record("<friday|day>"), record("<bo|name> <friday|day>"), CALL]
    for put, usable in ((Removed(), [CALL]), (Typed(words=WORDS), records)):
        step = Substitute(find=stretches("slot"), put=put, share=0.5)
        assert Annotator(tasks=(INTENT,), prepare=step).usable(records) == usable


@pytest.mark.spec("TASKS-11")
def test_a_task_about_removed_words_has_as_many_examples_in_every_round() -> None:
    """When there is nothing to ask in a round, the example of the first round returns."""
    stretch = Task(concept="slot", answer=Choice, asked_of="stretch")
    annotator = Annotator(tasks=(stretch,), prepare=Substitute(find=stretches("slot"), put=Removed(), share=0.5))
    examples = RenewedExamples(annotator, [CALL] * 9, spaces=SPACES, seed="0")
    assert 0 < len(examples) < 9
    for number in range(9):
        assert all(examples.in_round(number)(place).targets for place in range(len(examples)))


@pytest.mark.spec("PLACEHOLDERS-9")
def test_lengths_come_from_the_words_themselves() -> None:
    """As often as they occur, for a type or for all of them. The average is one number."""
    rng = numbers(0)
    drawn = [len(WORDS.draw(NAME, rng=rng)) for _ in range(3000)]
    assert drawn.count(2) / 3000 == pytest.approx(2 / 3, abs=0.03)
    assert (WORDS.average_length(NAME), WORDS.average_length(DAY), WORDS.average_length(SPAN)) == (3, 6, 4)


@pytest.mark.spec("PLACEHOLDERS-10")
@pytest.mark.parametrize(
    ("written", "text", "said"),
    [
        ("a [means concept:animal] runs", "a _ runs", [ANIMAL]),
        ("[slot:name][]", "__", [NAME, SPAN]),
        (
            "[ means concept:ice cream , slot:day ]!",
            "_!",
            [SPAN.feature("means", concept="ice cream").has_property("slot:day")],
        ),
        ("no placeholder", "no placeholder", []),
    ],
)
def test_a_template_is_written_as_in_the_thesis(written: str, text: str, said: list[Token]) -> None:
    """What is between brackets are features, and the rest is text."""
    read = template(written, name="request")
    assert marked(Record(origin=Origin(source="made up", position=0), segments=(read,))) == text
    assert [one.token for one in read.placeholders] == said


@pytest.mark.spec("PLACEHOLDERS-10")
@pytest.mark.parametrize("written", ["a [means concept:animal runs", "a means concept:animal] runs", "a [[slot:name]]"])
def test_half_a_bracket_is_refused(written: str) -> None:
    """It would be read as text by mistake."""
    with pytest.raises(ValueError, match="has no other half"):
        template(written, name="request")


def pair(*texts: str) -> Record:
    """Make a record of templates."""
    segments = tuple(template(text, name="text") for text in texts)
    return Record(
        origin=Origin(source="made up", position=0), segments=segments, labels=(Label("intent", Choice("call")),)
    )


ANIMALS = Words({ANIMAL: ["dog", "horse", "elephant"], DAY: ["friday"]})


def fill(one: Record, put: Put, seeds: Sequence[int]) -> list[Record]:
    """Do something with the placeholders of a template."""
    step = Substitute(find=placeholders, put=put, share=1)
    return [step(one, (), rng=numbers(seed)) for seed in seeds]


@pytest.mark.spec("PLACEHOLDERS-9", "PLACEHOLDERS-10")
def test_a_template_gets_other_lengths_in_every_round() -> None:
    """The placeholders stay, and say the same."""
    annotator = Annotator(tasks=(INTENT,), prepare=Substitute(find=placeholders, put=Typed(words=ANIMALS), share=1))
    examples = RenewedExamples(annotator, [pair("a [means concept:animal] runs")], spaces=SPACES, seed="0")
    seen = [examples.in_round(number)(0).input for number in range(30)]
    assert {text.length - len("a  runs") for text in seen} == {3, 5, 8}
    assert all(words_in(text) == [ANIMAL] for text in seen)


@pytest.mark.spec("PLACEHOLDERS-11")
def test_a_template_is_filled_in_with_words() -> None:
    """The same placeholder gets the same word, also in the other text, and after it got another length."""
    one = pair("a [means concept:animal] eats on [slot:day]", "on [slot:day] the [means concept:animal] eats")
    for start in (one, *fill(one, Typed(words=ANIMALS), [1])):
        made = fill(start, Replaced(words=ANIMALS), range(20))
        assert {tuple(segment.text for segment in own.segments) for own in made} == {
            (f"a {animal} eats on friday", f"on friday the {animal} eats") for animal in ("dog", "horse", "elephant")
        }
        assert not any(segment.placeholders for own in made for segment in own.segments)


@pytest.mark.spec("PLACEHOLDERS-11")
def test_other_placeholders_stay_where_they_are() -> None:
    """Only the slot of this text is replaced, and the placeholder after it moves along."""
    [segment] = pair("on friday a [means concept:animal] eats").segments
    one = Record(origin=CALL.origin, segments=(segment,), labels=(Label("slot", Choice("day"), At(0, 3, 9)),))
    assert marked(change(one, Removed())) == "on a _ eats"
    assert change(one, Removed()).segments[0].placeholders == (Placeholder(token=ANIMAL, start=5, end=6),)


@pytest.mark.spec("PLACEHOLDERS-11")
def test_words_that_are_missing_are_an_error() -> None:
    """A type without words, and a word without characters."""
    with pytest.raises(ValueError, match="no words for a placeholder that says 'has_property slot:name'"):
        fill(pair("[slot:name]"), Replaced(words=ANIMALS), [0])
    for words in ([], ["dog", ""]):
        with pytest.raises(ValueError, match="'means concept:animal', and none can be empty"):
            Words({ANIMAL: words})
    with pytest.raises(ValueError, match="no words have the label 'day'"):
        Words.labeled([CALL], "day")


@pytest.mark.parametrize(("start", "end"), [(0, 2), (4, 6), (4, 4), (2, 3), (3, 5)])
def test_a_placeholder_needs_room_in_the_text(start: int, end: int) -> None:
    """Not where characters are, outside of the text, or on another placeholder."""
    first = Placeholder(token=SPAN, start=2, end=4)
    Segment(name="text", text="ab  ", placeholders=(first,))
    with pytest.raises(ValueError, match="there is no room"):
        Segment(name="text", text="ab  ", placeholders=(first, Placeholder(token=SPAN, start=start, end=end)))
