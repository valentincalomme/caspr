"""Putting a model together. Shown in tutorial/model.md."""

# --8<-- [start:imports]
import torch
from torch import Tensor

from caspr.core.vocabulary import Vocabulary
from caspr.data.entailment import entailment_request
from caspr.data.features import Declare
from caspr.data.segments import SegmentInput
from caspr.data.ten_pairs import ten_pairs
from caspr.model.caspr import CasprModel
from caspr.model.connector import Connector, Projector
from caspr.model.encoder import TransformerEncoder
from caspr.model.merge import GatedMerge, Gates, LearnedGates
from caspr.model.predictor import Predictor
from caspr.model.reader import AttentionReader

# --8<-- [end:imports]


# --8<-- [start:build]
def small_model(vocabulary: Vocabulary, *, gates: Gates) -> CasprModel:
    """Build a model with random weights."""
    size = 64
    return CasprModel(
        merge=GatedMerge(symbols=len(vocabulary), size=32, gates=gates),
        connector=Connector(features=32, model=size),
        encoder=TransformerEncoder(size=size, layers=2, heads=4, dropout=0.0),
        reader=AttentionReader(size=size, layers=1, heads=4, dropout=0.0),
        projector=Projector(model=size, features=32),
    )


# --8<-- [end:build]


# --8<-- [start:examples]
declare = Declare(levels=1)
examples = [declare.example(example) for example in ten_pairs(build=SegmentInput())]
vocabulary = Vocabulary.of(token for example in examples for token in example.request.tokens())
# --8<-- [end:examples]


def test_an_untrained_model_answers_too() -> None:
    """The answer is a guess, but everything fits together."""
    # --8<-- [start:untrained]
    torch.manual_seed(0)
    model = small_model(vocabulary, gates=LearnedGates(size=32))
    predictor = Predictor(model=model, vocabulary=vocabulary)

    request = declare.request(entailment_request("a dog runs", "an animal runs", build=SegmentInput()))
    prediction = predictor.predict(request)

    assert prediction.answer in request.candidates
    assert prediction.distances[prediction.answer] == min(prediction.distances.values())
    # --8<-- [end:untrained]


def test_use_your_own_gates() -> None:
    """Any part can be replaced by one with the same protocol."""

    # --8<-- [start:own-gates]
    class EqualGates:
        """Counts everything equally."""

        def __call__(self, _: Tensor, roles: Tensor, __: Tensor, /) -> Tensor:
            """Return a 1 for every number of every source."""
            return roles.new_ones(len(roles), 2 * roles.shape[-1])

    model = small_model(vocabulary, gates=EqualGates())
    # --8<-- [end:own-gates]
    prediction = Predictor(model=model, vocabulary=vocabulary).predict(examples[0].request)
    assert len(prediction.distances) == 3
