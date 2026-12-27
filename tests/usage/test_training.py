"""Training a model, asking it something and scoring it. Shown in tutorial/training.md."""

from pathlib import Path

import pytest

# --8<-- [start:imports]
import torch

from caspr.core.vocabulary import Vocabulary
from caspr.data.entailment import ENTAILMENT, entailment_request
from caspr.data.features import Declare
from caspr.data.rounds import RoundsByLength
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.evaluation.scores import MostCommonAnswer, accuracy
from caspr.model.caspr import CasprModel
from caspr.model.connector import Connector, Projector
from caspr.model.encoder import TransformerEncoder
from caspr.model.merge import GatedMerge, LearnedGates
from caspr.model.predictor import Predictor
from caspr.model.reader import AttentionReader
from caspr.objective.hinge import RankingHinge
from caspr.training.fit import FitSettings, Training
from caspr.training.stopping import MaxExamples, NothingLeftToLearn

# --8<-- [end:imports]


# --8<-- [start:examples]
declare = Declare(levels=1)
examples = [declare.example(example) for example in ten_pairs(build=SegmentInput())]
# --8<-- [end:examples]


# --8<-- [start:training]
def small_training(*, rounds: int) -> Training:
    """Prepare to train a small model on the ten pairs."""
    vocabulary = Vocabulary()  # empty. Training adds what it meets
    torch.manual_seed(0)
    model = CasprModel(
        merge=GatedMerge(symbols=len(vocabulary), size=64, gates=LearnedGates(size=64)),
        connector=Connector(features=64, model=64),
        encoder=TransformerEncoder(size=64, layers=2, heads=4, dropout=0.0),
        reader=AttentionReader(size=64, layers=1, heads=4, dropout=0.0),
        projector=Projector(model=64, features=64),
    )
    return Training(
        model=model,
        examples=examples,
        vocabulary=vocabulary,
        objective=RankingHinge(),
        course=RoundsByLength([example.input.length for example in examples], batch_size=4, seed=0),
        rules=[NothingLeftToLearn()],
        settings=FitSettings(rounds=rounds, seed=0, learning_rate=1e-3, weight_decay=0.05),
    )


# --8<-- [end:training]


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    """A model that knows the ten pairs by heart."""
    # --8<-- [start:run]
    training = small_training(rounds=300)
    outcome = training.run()

    assert outcome.reason == "nothing left to learn"
    predictor = Predictor(model=training.model, vocabulary=training.vocabulary)
    # --8<-- [end:run]
    return predictor  # noqa: RET504, the page shows the name


def test_a_trained_model_answers(predictor: Predictor) -> None:
    """The first of the ten pairs."""
    # --8<-- [start:predict]
    request = declare.request(entailment_request("a dog runs", "an animal runs", build=SegmentInput()))

    assert predictor.predict(request).answer == ENTAILMENT
    # --8<-- [end:predict]


def test_a_request_without_features_works_too(predictor: Predictor) -> None:
    """The model reads other vectors than in training, so the distances differ."""
    # --8<-- [start:without-features]
    bare = entailment_request("a dog runs", "an animal runs", build=SegmentInput())

    assert predictor.predict(bare).distances != predictor.predict(declare.request(bare)).distances
    # --8<-- [end:without-features]


def test_score_a_model(predictor: Predictor) -> None:
    """The percentage of right answers, next to that of always giving the same one."""
    # --8<-- [start:score]
    right = [answer for example in examples for answer in example.answers()]
    given = [
        prediction.answer
        for prediction in predictor.predict_all([request for example in examples for request in example.requests()])
    ]
    assert accuracy(given, right) == 100

    always_the_same = MostCommonAnswer.learn(right)
    assert accuracy(always_the_same.answer([("", "")] * len(right)), right) == 40
    # --8<-- [end:score]


def test_stop_after_a_number_of_examples() -> None:
    """The first rule that applies ends training."""
    # --8<-- [start:stop]
    training = small_training(rounds=300)
    training.rules = [NothingLeftToLearn(), MaxExamples(limit=20)]
    outcome = training.run()

    assert outcome.reason == "examples"
    assert outcome.progress.examples == 20
    # --8<-- [end:stop]


def test_break_off_and_continue(tmp_path: Path) -> None:
    """The second part goes on where the first one stopped."""

    # --8<-- [start:checkpoint]
    class PowerCutError(Exception):
        """Something that breaks off training."""

    def cut_in_round_three(number: int) -> None:
        if number == 3:
            raise PowerCutError

    checkpoint = tmp_path / "small.ckpt"
    with pytest.raises(PowerCutError):
        small_training(rounds=5).run(on_round=cut_in_round_three, checkpoint=checkpoint)

    rounds: list[int] = []
    small_training(rounds=5).run(on_round=rounds.append, checkpoint=checkpoint)
    assert rounds == [3, 4, 5]
    # --8<-- [end:checkpoint]
