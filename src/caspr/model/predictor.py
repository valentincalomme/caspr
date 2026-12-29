"""Answers a request with a trained model.

Spec: specs/model/predictor.md
"""

import math
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor

from caspr.core.requests import Input, Request
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import Batch, Places, inputs_of, make_asked, make_batch, make_inputs
from caspr.model.caspr import CasprModel
from caspr.model.embedder import TokenEmbedder


@dataclass(frozen=True, kw_only=True)
class Prediction:
    """The distance to every candidate. The nearest is the answer."""

    distances: Mapping[Token, float]

    @property
    def answer(self) -> Token:
        """The nearest candidate."""
        return min(self.distances, key=self.distances.__getitem__)

    @property
    def gap(self) -> float:
        """How much farther the second nearest candidate is. A small gap is a close call."""
        nearest, second, *_ = sorted(self.distances.values())
        return second - nearest


class Predictor:
    """A model together with the vocabulary it was trained with."""

    def __init__(self, *, model: CasprModel, vocabulary: Vocabulary) -> None:
        """Keep both, so that they can't get mixed up later."""
        self.model = model
        self.vocabulary = vocabulary

    @property
    def embedder(self) -> TokenEmbedder:
        """Gives the vectors that this model uses for tokens."""
        return TokenEmbedder(merge=self.model.merge, vocabulary=self.vocabulary)

    def predict(self, request: Request) -> Prediction:
        """Compare the projection with every candidate, without dropout."""
        return self.predict_all([request])[0]

    def predict_all(self, requests: Sequence[Request], *, batch_size: int = 256) -> list[Prediction]:
        """Predict many requests, in their order."""
        predictions: dict[int, Prediction] = {}
        with self.quiet():
            for positions, batch in self._batches(requests, batch_size):
                found = _predictions(self.model(batch), batch.asked.candidate_tokens)
                predictions |= dict(zip(positions, found, strict=True))
        return [predictions[position] for position in range(len(requests))]

    def project_all(self, requests: Sequence[Request], *, batch_size: int = 256) -> Tensor:
        """Return the projections of many requests, in their order, of shape (requests, size of the features)."""
        found: dict[int, Tensor] = {}
        with self.quiet():
            for positions, batch in self._batches(requests, batch_size):
                encoded = self.model.encode(batch.inputs, batch.input_places)
                found |= dict(zip(positions, self.model.project(batch.asked, encoded, batch.input_places), strict=True))
        return torch.stack([found[position] for position in range(len(requests))])

    def read(self, inputs: Sequence[Input], *, batch_size: int = 64) -> Reading:
        """Read these inputs, to ask about them more than once."""
        return Reading(self, inputs, batch_size=batch_size)

    @property
    def device(self) -> torch.device:
        """Where the model is."""
        return next(self.model.parameters()).device

    @contextmanager
    def quiet(self) -> Generator[None]:
        """Turn off dropout and learning for a while."""
        training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            self.model.train(training)

    def _batches(self, requests: Sequence[Request], size: int) -> Iterator[tuple[list[int], Batch]]:
        """Go through the requests. Those of similar length go together, which is faster."""
        order = sorted(range(len(requests)), key=lambda position: requests[position].input.length)
        for start in range(0, len(order), size):
            positions = order[start : start + size]
            yield positions, make_batch([requests[one] for one in positions], self.vocabulary).to(self.device)


@dataclass(frozen=True, kw_only=True)
class _Part:
    """Some of the inputs, as the encoder left them. An input is known by its identity."""

    encoded: Tensor
    places: Places
    rows: Mapping[int, int]


class Reading:
    """Inputs that were read, so that anything can be asked about them without reading them again."""

    def __init__(self, predictor: Predictor, inputs: Sequence[Input], *, batch_size: int) -> None:
        """Read all of them, those of similar length together."""
        self._predictor = predictor
        self._parts: list[_Part] = []
        self._inputs = inputs  # what is known by its identity has to stay
        order = sorted(inputs, key=lambda one: one.length)
        with predictor.quiet():
            for start in range(0, len(order), batch_size):
                own = order[start : start + batch_size]
                ids, places = make_inputs(own, predictor.vocabulary)
                places = places.to(predictor.device)
                encoded = predictor.model.encode(ids.to(predictor.device), places)
                rows = {id(one): row for row, one in enumerate(own)}
                self._parts.append(_Part(encoded=encoded, places=places, rows=rows))

    def predict_all(self, requests: Sequence[Request]) -> list[Prediction]:
        """Predict requests about these inputs, in their order."""
        predictions: dict[int, Prediction] = {}
        with self._predictor.quiet():
            for part in self._parts:
                positions = [number for number, one in enumerate(requests) if id(one.input) in part.rows]
                if positions:
                    found = self._answer(part, [requests[number] for number in positions])
                    predictions |= dict(zip(positions, found, strict=True))
        return [predictions[position] for position in range(len(requests))]

    def _answer(self, part: _Part, requests: Sequence[Request]) -> list[Prediction]:
        asked = make_asked(requests, self._predictor.vocabulary).to(self._predictor.device)
        rows = [part.rows[id(one)] for one in inputs_of(requests)]
        distances = self._predictor.model.answer(asked, part.encoded[rows], part.places.rows(rows))
        return _predictions(distances, asked.candidate_tokens)


def _predictions(distances: Tensor, candidates: Sequence[Token]) -> list[Prediction]:
    """Leave out what was not asked for."""
    return [
        Prediction(
            distances={token: number for token, number in zip(candidates, own, strict=True) if number < math.inf}
        )
        for own in distances.tolist()
    ]
