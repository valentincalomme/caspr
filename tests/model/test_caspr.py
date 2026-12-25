"""Tests of the whole model and of predicting with it."""

import pytest
import torch
from torch import Tensor

from caspr.core.requests import Input, PlacedToken, Request
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import Places, TokenIds, make_batch
from caspr.model.caspr import CasprModel
from caspr.model.encoder import TransformerEncoder
from caspr.model.identity import IdentityMerge
from caspr.model.predictor import Prediction, Predictor
from caspr.model.reader import AttentionReader

A, B, C = (Token.of(f"letter:{name}") for name in "abc")
TASK = Token.of("task:first_letter")
CHARACTERS = Input(
    tokens=tuple(PlacedToken(token=Token.of(f"character:{name}"), start=i, end=i + 1) for i, name in enumerate("cab"))
)
VOCABULARY = Vocabulary.of([A, B, C, TASK, *(placed.token for placed in CHARACTERS.tokens)])


def request_with(*candidates: Token) -> Request:
    """Place the task on the whole input."""
    return Request(input=CHARACTERS, task=PlacedToken(token=TASK, start=0, end=3), candidates=candidates)


def random_model(*, dropout: float = 0.0) -> CasprModel:
    """A tiny model with random weights."""
    return CasprModel(
        merge=IdentityMerge(symbols=len(VOCABULARY), size=16),
        encoder=TransformerEncoder(size=16, layers=1, heads=2, dropout=dropout),
        reader=AttentionReader(size=16, layers=1, heads=2, dropout=dropout),
    )


class CountingMerge:
    """Gives vectors that are easy to follow, and remembers how many tokens it was asked for."""

    def __init__(self) -> None:
        """Start with nothing asked."""
        self.asked: list[int] = []

    def __call__(self, tokens: TokenIds, /) -> Tensor:
        """Put a 1 at the number of the value."""
        self.asked.append(tokens.where.shape[1])
        return torch.nn.functional.one_hot(tokens.values[tokens.where], len(VOCABULARY)).float()


def no_encoder(vectors: Tensor, _: Places, /) -> Tensor:
    """Leave the input as it is."""
    return vectors


def read_first(_: Tensor, __: Places, encoded: Tensor, ___: Places, /) -> Tensor:
    """Always project to the first token of the input."""
    return encoded[:, :1]


@pytest.mark.spec("MODEL-1", "MODEL-3")
def test_all_parts_can_be_replaced() -> None:
    """Three simple stand-ins work without any change to the model, and one merge serves all tokens."""
    merge = CountingMerge()
    model = CasprModel(merge=merge, encoder=no_encoder, reader=read_first)
    batch = make_batch([request_with(CHARACTERS.tokens[0].token, A)], VOCABULARY)
    torch.testing.assert_close(model(batch), torch.tensor([[0.0, 2**0.5]]))
    assert sorted(merge.asked) == [1, 2, 3]


@pytest.mark.spec("MODEL-2", "MODEL-4")
def test_only_what_was_asked_for_gets_a_distance() -> None:
    """Another request in the batch adds candidates, and changes nothing for the first."""
    model = random_model()
    alone = model(make_batch([request_with(A, B)], VOCABULARY))
    together = model(make_batch([request_with(A, B), request_with(B, C)], VOCABULARY))
    torch.testing.assert_close(together[0, :2], alone[0])
    assert together.isinf().tolist() == [[False, False, True], [True, False, False]]


@pytest.mark.spec("PREDICTOR-1")
def test_the_nearest_candidate_is_the_answer() -> None:
    """Small distance, right answer."""
    assert Prediction(distances={A: 1.2, B: 0.3, C: 0.9}).answer == B


@pytest.mark.spec("PREDICTOR-2", "PREDICTOR-3")
@pytest.mark.parametrize("training", [True, False])
def test_dropout_does_not_touch_predictions(*, training: bool) -> None:
    """Predicting in the middle of training gives a fixed answer, and lets training go on."""
    model = random_model(dropout=0.5).train(training)
    predictor = Predictor(model=model, vocabulary=VOCABULARY)
    assert predictor.predict(request_with(A, B)) == predictor.predict(request_with(A, B))
    assert model.training is training


@pytest.mark.spec("PREDICTOR-4")
def test_leaving_out_the_nearest_gives_the_next() -> None:
    """Candidates are part of the request, not of the model. Thesis: 3.5.1."""
    predictor = Predictor(model=random_model(), vocabulary=VOCABULARY)
    every = predictor.predict(request_with(A, B, C)).distances
    nearest, second, third = sorted(every, key=every.__getitem__)
    assert predictor.predict(request_with(third, second)).answer == second
    assert predictor.predict(request_with(third, nearest)).answer == nearest


@pytest.mark.spec("PREDICTOR-4")
def test_a_request_can_be_all_new() -> None:
    """There is always a prediction. A task, a character and a candidate that the model never saw."""
    new = Input(tokens=(PlacedToken(token=Token.of("character:\u00df"), start=0, end=1),))
    task = PlacedToken(token=Token.of("task:new"), start=0, end=1)
    request = Request(input=new, task=task, candidates=(A, Token.of("weather:rain")))
    prediction = Predictor(model=random_model(), vocabulary=VOCABULARY).predict(request)
    assert prediction.answer in request.candidates


@pytest.mark.spec("PREDICTOR-5")
def test_many_requests_are_answered_as_one_by_one() -> None:
    """Whatever is in the same batch, a request gets its own candidates and its own distances."""
    predictor = Predictor(model=random_model(), vocabulary=VOCABULARY)
    requests = [request_with(A, B), request_with(B, C), request_with(C, B, A)]
    together = predictor.predict_all(requests, batch_size=2)
    for request, prediction in zip(requests, together, strict=True):
        alone = predictor.predict(request)
        assert dict(prediction.distances) == pytest.approx(dict(alone.distances), abs=1e-5)
