"""Letting a model write. Shown in tutorial/producing.md."""

# --8<-- [start:imports]
from collections.abc import Sequence
from random import Random

from caspr.core.requests import Request
from caspr.core.tokens import Token
from caspr.data.items import Item, Origin
from caspr.data.segments import Segment, SegmentInput
from caspr.data.tasks import END, Produce
from caspr.experiments.first_prediction import learn_by_heart

# --8<-- [end:imports]


def test_write_plurals() -> None:
    """Learned by heart, one character at a time."""
    # --8<-- [start:task]
    singular, plural = Token(segment="singular"), Token(segment="plural")
    pairs = [("dog", "dogs"), ("baby", "babies"), ("bus", "buses")]
    items = [
        Item(
            origin=Origin(source="made up", item=one, line=line, language="en"),
            segments=(Segment(token=singular, text=one), Segment(token=plural, text=several)),
        )
        for line, (one, several) in enumerate(pairs)
    ]
    letters = tuple(Token(character=letter) for letter in "abcdefghijklmnopqrstuvwxyz")
    write_plural = Produce(
        task=Token(task="plural"), source=singular, target=plural, characters=letters, build=SegmentInput()
    )
    # --8<-- [end:task]
    # --8<-- [start:examples]
    examples = write_plural.examples(items, rng=Random(0))  # noqa: S311, not about secrets

    assert [example.answer.value for example in examples[:5]] == ["d", "o", "g", "s", "end"]
    assert examples[4].answer == END
    # --8<-- [end:examples]
    # --8<-- [start:write]
    predictor, _ = learn_by_heart(examples, seed=0, rounds=300)

    def answer(requests: Sequence[Request]) -> list[Token]:
        return [prediction.answer for prediction in predictor.predict_all(requests)]

    assert write_plural.write(["dog", "baby", "bus"], answer=answer, at_most=10) == ["dogs", "babies", "buses"]
    # --8<-- [end:write]
