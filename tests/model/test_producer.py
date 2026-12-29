"""Tests of writing texts, one character at a time, all at once and in rounds."""

import random
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial

import pytest

from caspr.core.requests import END, NewText, Request
from caspr.core.tokens import Token
from caspr.data.records import Label, Origin, Record, Segment, Text
from caspr.data.segments import SegmentInput, Shown
from caspr.data.tasks import Annotator, RenewedExamples, Task, make_examples
from caspr.experiments.first_prediction import learn_by_heart
from caspr.model.predictor import Prediction, Predictor
from caspr.model.producer import AllAtOnce, InRounds, OneAtATime, Producer, write

LETTERS = tuple("abcdeghinorstuy")
SPACES = {"character": LETTERS}
CANDIDATES = (*(Token(character=one) for one in LETTERS), END)
PLURAL = Task(concept="plural", answer=Text)
WORDS = {"dog": "dogs", "baby": "babies", "bus": "buses", "tree": "trees"}
numbers = partial(random.Random, 0)  # the same ones for every test
PRODUCERS: tuple[Producer, ...] = (OneAtATime(), AllAtOnce(), InRounds(rounds=4))


def name_of(producer: Producer) -> str:
    """Show which way a test is about."""
    return type(producer).__name__


def record(word: str) -> Record:
    """A word with its plural."""
    labels = (Label("plural", Text(WORDS[word])),)
    return Record(
        origin=Origin(source="made up", position=0), segments=(Segment(name="word", text=word),), labels=labels
    )


@pytest.fixture(scope="module", params=PRODUCERS, ids=name_of)
def learned(request: pytest.FixtureRequest) -> tuple[Producer, Predictor, list[NewText]]:
    """A model that learned the plurals in one of the ways, and what it is asked to write."""
    producer: Producer = request.param
    annotator, records = Annotator(tasks=(PLURAL,), producer=producer), [record(word) for word in WORDS]
    examples = make_examples(annotator, records, spaces=SPACES, seed="0")
    renewed = RenewedExamples(annotator, records, spaces=SPACES, seed="0").in_round if producer.varies else None
    predictor, _ = learn_by_heart(examples, seed=0, rounds=300, in_round=renewed)
    return producer, predictor, [annotator.new_text(PLURAL, one, spaces=SPACES) for one in records]


@pytest.mark.spec("PRODUCER-1", "PRODUCER-2")
def test_what_was_learned_is_written(learned: tuple[Producer, Predictor, list[NewText]]) -> None:
    """The encoder gets every text once, and never anything that was written."""
    producer, predictor, texts = learned
    read: list[int] = []
    hook = predictor.model.encoder.register_forward_pre_hook(  # ty: ignore[missing-attribute]
        lambda _, given: read.append(int(given[1].present.sum()))
    )
    assert write(predictor, producer, texts, at_most=9) == list(WORDS.values())
    hook.remove()
    assert read == [sum(len(text.input.tokens) for text in texts)]


@pytest.mark.spec("PRODUCER-5")
def test_one_by_one_gives_the_same(learned: tuple[Producer, Predictor, list[NewText]]) -> None:
    """Also for words that it never learned, where it could have gone either way."""
    producer, predictor, texts = learned
    new = [
        NewText(
            input=SegmentInput()([Shown(token=Token(segment="word"), text=word)]),
            task=text.task,
            candidates=text.candidates,
        )
        for word, text in zip(("cat", "hero", "sun", "body"), texts, strict=True)
    ]
    together = write(predictor, producer, [*texts, *new], at_most=9)
    assert together == [one for text in [*texts, *new] for one in write(predictor, producer, [text], at_most=9)]


class Scripted:
    """Stands in for a model that always wants to write the same text, and remembers what it is asked."""

    def __init__(self, text: str, *, gaps: Callable[[int], float] = lambda _: 1.0) -> None:
        """Say how sure it is of every place."""
        self.right = [*(Token(character=one) for one in text), *[END] * 20]
        self.gaps = gaps
        self.asked: list[Sequence[Request]] = []

    def __call__(self, requests: Sequence[Request], /) -> list[Prediction]:
        """Put the right answer first, and all others behind it by the gap."""
        self.asked.append(requests)
        return [
            Prediction(
                distances={
                    token: 0.0 if token == self.right[one.task.start] else self.gaps(one.task.start)
                    for token in one.candidates
                }
            )
            for one in requests
        ]

    def steps(self) -> list[dict[int, str]]:
        """What was seen at each step, for every place that was asked for, with a dot for the end."""
        return [
            {
                one.task.start: "".join("." if put.token == END else put.token.value for put in one.written)
                for one in step
            }
            for step in self.asked
        ]


def new_text(word: str = "bus") -> NewText:
    """What has to be written about a word."""
    text = SegmentInput()([Shown(token=Token(segment="word"), text=word)])
    return NewText(input=text, task=PLURAL.token, candidates=CANDIDATES)


@pytest.mark.spec("PRODUCER-4")
@pytest.mark.parametrize("producer", PRODUCERS, ids=name_of)
def test_a_text_ends_at_the_first_end(producer: Producer) -> None:
    """Or at the limit, if it would be longer."""
    assert producer.fill([new_text(), new_text()], Scripted("buses"), at_most=9) == ["buses"] * 2
    assert producer.fill([new_text()], Scripted("buses"), at_most=4) == ["buse"]
    assert producer.fill([new_text()], Scripted(""), at_most=4) == [""]


@pytest.mark.spec("PRODUCER-3")
@pytest.mark.parametrize("producer", PRODUCERS, ids=name_of)
def test_no_character_sees_its_own_answer(producer: Producer) -> None:
    """In training nor in use."""
    rng = numbers()
    for _ in range(50):
        blanks = producer.blanks(5, rng=rng)
        assert blanks
        assert all(blank.place not in blank.seen for blank in blanks)
    model = Scripted("buses")
    producer.fill([new_text()], model, at_most=9)
    assert all(one.task.start not in {put.start for put in one.written} for step in model.asked for one in step)


@pytest.mark.spec("PRODUCER-6")
def test_one_at_a_time_sees_what_came_before() -> None:
    """The same in training as in use. A text that is done isn't asked about anymore."""
    assert [(place, list(seen)) for place, seen in OneAtATime().blanks(2, rng=numbers())] == [
        (0, []),
        (1, [0]),
        (2, [0, 1]),
    ]
    model = Scripted("bus")
    OneAtATime().fill([new_text()], model, at_most=9)
    assert model.steps() == [{0: ""}, {1: "b"}, {2: "bu"}, {3: "bus"}]


@pytest.mark.spec("PRODUCER-7")
def test_all_at_once_sees_nothing() -> None:
    """In training up to three places after the end, and in use up to the limit."""
    assert [(place, list(seen)) for place, seen in AllAtOnce(spare=3).blanks(2, rng=numbers())] == [
        (place, []) for place in range(6)
    ]
    model = Scripted("bus")
    AllAtOnce().fill([new_text()], model, at_most=9)
    assert model.steps() == [dict.fromkeys(range(9), "")]


@pytest.mark.spec("PRODUCER-8")
def test_in_rounds_any_places_can_be_hidden() -> None:
    """Every number of places is as likely as any other, and those that are not asked for are seen."""
    rng, counts = numbers(), Counter[int]()
    for _ in range(700):
        blanks = InRounds(spare=3).blanks(3, rng=rng)
        asked = {blank.place for blank in blanks}
        counts[len(asked)] += 1
        assert all(set(blank.seen) == set(range(7)) - asked for blank in blanks)
    assert set(counts) == set(range(1, 8))
    assert max(counts.values()) < 2 * min(counts.values())


@pytest.mark.spec("PRODUCER-9")
def test_in_rounds_the_least_certain_are_asked_again() -> None:
    """The first places are the least certain here. The first end cuts off all but one place after it."""
    model = Scripted("bus", gaps=lambda place: 1.0 + place)
    assert InRounds(spare=1, rounds=5).fill([new_text()], model, at_most=9) == ["bus"]
    first, *others = model.steps()
    assert first == dict.fromkeys(range(9), "")
    assert others == [dict.fromkeys(range(count), "bus.."[count:]) for count in (4, 3, 2, 1)]


@pytest.mark.spec("PRODUCER-9")
def test_what_is_asked_again_can_change() -> None:
    """The model takes back the most uncertain character once it sees the others. The rest stays."""
    wrong, right = Scripted("bas", gaps=lambda place: 0.1 if place == 1 else 1.0), Scripted("bus")

    def ask(requests: Sequence[Request]) -> list[Prediction]:
        return (right if requests[0].written else wrong)(requests)

    assert InRounds(spare=0, rounds=4).fill([new_text()], ask, at_most=5) == ["bus"]
    assert InRounds(spare=0, rounds=1).fill([new_text()], ask, at_most=5) == ["bas"]
    with pytest.raises(ValueError, match="at least 1 round"):
        InRounds(rounds=0)


@pytest.mark.spec("PRODUCER-10")
def test_the_certainty_is_the_gap_to_the_second_nearest() -> None:
    """The third candidate doesn't count."""
    a, b, c = CANDIDATES[:3]
    assert Prediction(distances={a: 0.9, b: 0.2, c: 0.5}).gap == pytest.approx(0.3)
