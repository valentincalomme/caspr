"""Tests of the whole model and of predicting with it."""

from dataclasses import replace

import pytest
import torch
from torch import Tensor

from caspr.core.requests import Input, NewText, PlacedToken, Request
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import Places, TokenIds, make_batch
from caspr.model.caspr import CasprModel
from caspr.model.connector import Connector, Projector
from caspr.model.encoder import TransformerEncoder
from caspr.model.merge import GatedMerge, LearnedGates
from caspr.model.predictor import Prediction, Predictor
from caspr.model.reader import AttentionReader

A, B, C = (Token(letter=name) for name in "abc")
TASK = Token(task="first_letter")
CHARACTERS = Input(
    tokens=tuple(PlacedToken(token=Token(character=name), start=i, end=i + 1) for i, name in enumerate("cab"))
)
VOCABULARY = Vocabulary.of([A, B, C, TASK, *(placed.token for placed in CHARACTERS.tokens)])


def request_with(*candidates: Token) -> Request:
    """Place the task on the whole input."""
    return Request(input=CHARACTERS, task=PlacedToken(token=TASK, start=0, end=3), candidates=candidates)


def random_model(*, dropout: float = 0.0) -> CasprModel:
    """A tiny model with random weights."""
    return CasprModel(
        merge=GatedMerge(symbols=len(VOCABULARY), size=12, gates=LearnedGates(size=12)),
        connector=Connector(features=12, model=16),
        encoder=TransformerEncoder(size=16, layers=1, heads=2, dropout=dropout),
        reader=AttentionReader(size=16, layers=1, heads=2, dropout=dropout),
        projector=Projector(model=16, features=12),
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


def unchanged(vectors: Tensor, /) -> Tensor:
    """Keep the size."""
    return vectors


def no_encoder(vectors: Tensor, _: Places, /) -> Tensor:
    """Leave the input as it is."""
    return vectors


def read_first(_: Tensor, __: Places, encoded: Tensor, ___: Places, ____: Tensor, /) -> Tensor:
    """Always project to the first token of the input."""
    return encoded[:, :1]


@pytest.mark.spec("MODEL-1", "MODEL-3", "MODEL-5")
def test_all_parts_can_be_replaced() -> None:
    """Simple stand-ins work without any change to the model, and one merge serves all tokens."""
    merge = CountingMerge()
    model = CasprModel(merge=merge, connector=unchanged, encoder=no_encoder, reader=read_first, projector=unchanged)
    batch = make_batch([request_with(CHARACTERS.tokens[0].token, A)], VOCABULARY)
    torch.testing.assert_close(model(batch), torch.tensor([[0.0, (2 / len(VOCABULARY)) ** 0.5]]))
    assert sorted(merge.asked) == [1, 2, 3]


@pytest.mark.spec("CONNECT-2")
def test_input_and_task_go_through_the_same_layer() -> None:
    """The candidates don't go through it."""
    model, seen = random_model(), []
    assert isinstance(model.connector, Connector)
    model.connector.register_forward_pre_hook(lambda _, given: seen.append(given[0].shape))
    model(make_batch([request_with(A, B)], VOCABULARY))
    assert seen == [(1, 3, 12), (1, 1, 12)]


@pytest.mark.spec("CONNECT-4")
def test_candidates_are_compared_as_the_merge_gives_them() -> None:
    """So a distance can be worked out from the projection and the embedder alone."""
    model, seen = random_model(), []
    assert isinstance(model.projector, Projector)
    model.projector.register_forward_hook(lambda _, __, given: seen.append(given[0, 0]))
    distances = model(make_batch([request_with(A, B)], VOCABULARY))[0]
    candidates = Predictor(model=model, vocabulary=VOCABULARY).embedder.embed_all([A, B])
    torch.testing.assert_close(distances, torch.stack([(seen[0] - one).square().mean().sqrt() for one in candidates]))


@pytest.mark.spec("MODEL-2", "MODEL-4")
def test_only_what_was_asked_for_gets_a_distance() -> None:
    """Another request in the batch adds candidates, and changes nothing for the first."""
    model = random_model()
    alone = model(make_batch([request_with(A, B)], VOCABULARY))
    together = model(make_batch([request_with(A, B), request_with(B, C)], VOCABULARY))
    torch.testing.assert_close(together[0, :2], alone[0])
    assert together.isinf().tolist() == [[False, False, True], [True, False, False]]


@pytest.mark.spec("MODEL-7")
def test_only_who_sees_what_is_written_uses_it() -> None:
    """Two requests about the same text, one with a character before it. The encoder reads the same as without."""
    model, new, read = random_model(), NewText(input=CHARACTERS, task=TASK, candidates=(A, B)), list[Tensor]()
    model.encoder.register_forward_pre_hook(lambda _, given: read.append(given[0]))  # ty: ignore[missing-attribute]
    without, other = new.ask(1), new.ask(1, [new.put(0, C)])
    alone = model(make_batch([without], VOCABULARY))
    both = model(make_batch([without, other], VOCABULARY))
    torch.testing.assert_close(both[0], alone[0])
    assert not torch.allclose(both[1], alone[0])
    torch.testing.assert_close(*read)


@pytest.mark.spec("PREDICTOR-6")
def test_inputs_can_be_read_once_and_asked_often() -> None:
    """In parts, and in another order than they were read in."""
    model, read = random_model(dropout=0.5), list[int]()
    model.encoder.register_forward_pre_hook(lambda _, given: read.append(len(given[0])))  # ty: ignore[missing-attribute]
    predictor = Predictor(model=model, vocabulary=VOCABULARY)
    texts = [CHARACTERS, Input(tokens=CHARACTERS.tokens[:1]), Input(tokens=CHARACTERS.tokens[:2])]
    requests = [replace(request_with(A, B, C), input=text) for text in texts]
    reading = predictor.read(texts, batch_size=2)
    assert read == [2, 1]
    for asked in (requests, requests[::-1], requests[1:2]):
        for one, other in zip(reading.predict_all(asked), predictor.predict_all(asked), strict=True):
            assert one.distances == pytest.approx(other.distances, abs=1e-5)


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
    new = Input(tokens=(PlacedToken(token=Token(character="ß"), start=0, end=1),))
    task = PlacedToken(token=Token(task="new"), start=0, end=1)
    request = Request(input=new, task=task, candidates=(A, Token(weather="rain")))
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
