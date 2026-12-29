"""Templates, and texts without some of their words. Shown in tutorial/templates.md."""

# ruff: noqa: S311, the random numbers are not about secrets

import random

# --8<-- [start:imports]
from caspr.core.tokens import Token
from caspr.data.features import Declare, DeclaredFeatures
from caspr.data.placeholders import (
    Replaced,
    Substitute,
    Typed,
    Words,
    placeholders,
    stretches,
    template,
)
from caspr.data.records import At, Choice, Label, Origin, Record, Segment
from caspr.data.segments import SPAN
from caspr.data.tasks import Annotator, RenewedExamples, Task, make_examples
from caspr.data.words import WordSpans
from caspr.experiments.first_prediction import learn_by_heart

# --8<-- [end:imports]

# --8<-- [start:templates]
MADE_UP = Origin(source="made up", position=0)
ENGLISH = Label("language", Choice("english"))
TEMPLATES = [
    Record(
        origin=MADE_UP,
        segments=(template(text, name="sentence"),),
        labels=(Label("alive", Choice(answer)), ENGLISH),
    )
    for text, answer in (
        ("the [means concept:animal] waits", "yes"),
        ("the [means concept:vehicle] waits", "no"),
    )
]
# --8<-- [end:templates]

# --8<-- [start:words]
ANIMAL = SPAN.feature("means", concept="animal")
VEHICLE = SPAN.feature("means", concept="vehicle")
WORDS = Words({ANIMAL: ["dog", "horse", "elephant"], VEHICLE: ["car", "truck", "bicycle"]})
# --8<-- [end:words]


def test_a_placeholder_is_one_token() -> None:
    """With features and a place, and without characters."""
    # --8<-- [start:placeholder]
    sentence = template("the [means concept:animal] waits", name="sentence")
    [animal] = sentence.placeholders
    assert str(animal.token) == "segment:word"
    assert [str(feature.token) for feature, _ in animal.token.features] == ["concept:animal"]
    # --8<-- [end:placeholder]


def test_fill_in_a_template() -> None:
    """With words, or with another length."""
    # --8<-- [start:fill]
    fill = Substitute(find=placeholders, put=Replaced(words=WORDS), share=1)
    rng = random.Random(0)
    filled = [fill(TEMPLATES[0], (), rng=rng).segments[0].text for _ in range(20)]
    assert set(filled) == {"the dog waits", "the horse waits", "the elephant waits"}
    # --8<-- [end:fill]


def test_learn_from_templates() -> None:
    """What is learned from a template holds for a word that is declared to mean the same."""
    # --8<-- [start:learn]
    lengths = Substitute(find=placeholders, put=Typed(words=WORDS), share=1)
    alive = Task(concept="alive", answer=Choice, candidates=("yes", "no"), space="answer")
    spaces = {"alive": ("yes", "no")}
    known = DeclaredFeatures(
        {
            Token(english="horse"): {"means": "concept:animal"},
            Token(english="truck"): {"means": "concept:vehicle"},
        }
    )
    declare = Declare(levels=1, words=WordSpans(known=known))

    learning = Annotator(tasks=(alive,), known=("language",), prepare=lengths)
    renewed = RenewedExamples(learning, TEMPLATES, spaces=spaces, seed="0")
    rounds = [renewed.in_round(number) for number in range(5)]
    examples = [declare.example(example(position)) for example in rounds for position in range(2)]
    predictor, _ = learn_by_heart(examples, seed=0, rounds=100)
    # --8<-- [end:learn]

    # --8<-- [start:real]
    def real(text: str) -> str:
        record = Record(
            origin=MADE_UP,
            segments=(Segment(name="sentence", text=text),),
            labels=(Label("alive", Choice("yes")), ENGLISH),
        )
        annotator = Annotator(tasks=(alive,), known=("language",))
        [example] = make_examples(annotator, [record], spaces=spaces, seed="0")
        return predictor.predict(declare.example(example).requests()[0]).answer.value

    assert real("the horse waits") == "yes"
    assert real("the truck waits") == "no"
    # --8<-- [end:real]


def test_take_words_out() -> None:
    """The label says which words, and what the placeholder says."""
    # --8<-- [start:redact]
    call = Record(
        origin=MADE_UP,
        segments=(Segment(name="request", text="call mary on friday"),),
        labels=(
            Label("slot", Choice("person"), At(0, 5, 9)),
            Label("slot", Choice("date"), At(0, 13, 19)),
        ),
    )
    lengths = Words.labeled([call], "slot")
    redact = Substitute(find=stretches("slot"), put=Typed(words=lengths), share=1)
    [request] = redact(call, (), rng=random.Random(0)).segments
    assert request.text == "call      on       "
    assert [one.token.features[0].feature.token.value for one in request.placeholders] == ["person", "date"]
    # --8<-- [end:redact]
