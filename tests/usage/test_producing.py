"""Letting a model write. Shown in tutorial/producing.md."""

# --8<-- [start:imports]
from collections.abc import Sequence

from caspr.core.requests import Request
from caspr.core.tokens import Token
from caspr.data.records import Label, Origin, Record, Segment, Text
from caspr.data.tasks import END, Annotator, Task, make_examples, write
from caspr.experiments.first_prediction import learn_by_heart

# --8<-- [end:imports]


def test_write_plurals() -> None:
    """Learned by heart, one character at a time."""
    # --8<-- [start:task]
    pairs = [("dog", "dogs"), ("baby", "babies"), ("bus", "buses")]
    records = [
        Record(
            origin=Origin(source="made up", position=position),
            segments=(Segment(name="word", text=singular),),
            labels=(Label("plural", Text(plural)),),
        )
        for position, (singular, plural) in enumerate(pairs)
    ]
    spaces = {"character": tuple("abcdefghijklmnopqrstuvwxyz")}

    plural = Task(concept="plural", answer=Text)
    annotator = Annotator(tasks=(plural,))
    # --8<-- [end:task]
    # --8<-- [start:examples]
    examples = make_examples(annotator, records, spaces=spaces, seed="0")

    answers = [answer for example in examples for answer in example.answers()]
    assert [answer.value for answer in answers[:5]] == ["d", "o", "g", "s", "end"]
    assert answers[4] == END
    # --8<-- [end:examples]
    # --8<-- [start:write]
    predictor, _ = learn_by_heart(examples, seed=0, rounds=300)

    def predict(requests: Sequence[Request]) -> list[Token]:
        return [prediction.answer for prediction in predictor.predict_all(requests)]

    written = write(annotator, records, task=plural, spaces=spaces, predict=predict, at_most=10)
    assert written == ["dogs", "babies", "buses"]
    # --8<-- [end:write]
