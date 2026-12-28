"""Letting a model write. Shown in tutorial/producing.md."""

import pytest

# --8<-- [start:imports]
from caspr.data.records import Label, Origin, Record, Segment, Text
from caspr.data.tasks import Annotator, RenewedExamples, Task, make_examples
from caspr.experiments.first_prediction import learn_by_heart
from caspr.model.producer import AllAtOnce, InRounds, OneAtATime, write

# --8<-- [end:imports]

# --8<-- [start:task]
PAIRS = [("dog", "dogs"), ("baby", "babies"), ("bus", "buses")]
RECORDS = [
    Record(
        origin=Origin(source="made up", position=position),
        segments=(Segment(name="word", text=singular),),
        labels=(Label("plural", Text(plural)),),
    )
    for position, (singular, plural) in enumerate(PAIRS)
]
SPACES = {"character": tuple("abcdefghijklmnopqrstuvwxyz")}
PLURAL = Task(concept="plural", answer=Text)
# --8<-- [end:task]


def test_write_one_character_at_a_time() -> None:
    """Learned by heart."""
    # --8<-- [start:examples]
    producer = OneAtATime()
    annotator = Annotator(tasks=(PLURAL,), producer=producer)
    examples = make_examples(annotator, RECORDS, spaces=SPACES, seed="0")

    dogs = examples[0]
    assert [answer.value for answer in dogs.answers()] == ["d", "o", "g", "s", "end"]
    assert [placed.token.value for placed in dogs.targets[3].written] == ["d", "o", "g"]
    # --8<-- [end:examples]
    # --8<-- [start:write]
    predictor, _ = learn_by_heart(examples, seed=0, rounds=300)

    texts = [annotator.new_text(PLURAL, record, spaces=SPACES) for record in RECORDS]
    assert write(predictor, producer, texts, at_most=10) == ["dogs", "babies", "buses"]
    # --8<-- [end:write]


@pytest.mark.parametrize("producer", [AllAtOnce(), InRounds()])
def test_write_in_another_way(producer: AllAtOnce | InRounds) -> None:
    """Only the producer differs. Some of them ask for other places in every round."""
    # --8<-- [start:others]
    annotator = Annotator(tasks=(PLURAL,), producer=producer)
    renewed = RenewedExamples(annotator, RECORDS, spaces=SPACES, seed="0")
    examples = [renewed.in_round(0)(position) for position in range(len(renewed))]
    predictor, _ = learn_by_heart(examples, seed=0, rounds=300, in_round=renewed.in_round)

    texts = [annotator.new_text(PLURAL, record, spaces=SPACES) for record in RECORDS]
    assert write(predictor, producer, texts, at_most=10) == ["dogs", "babies", "buses"]
    # --8<-- [end:others]
