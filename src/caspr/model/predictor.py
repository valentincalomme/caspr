"""Answers a request with a trained model.

Spec: specs/model/predictor.md
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from caspr.core.requests import Request
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import Batch, make_batch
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
        for positions, batch in self._batches(requests, batch_size):
            for position, distances in zip(positions, self.model(batch).tolist(), strict=True):
                named = zip(batch.candidate_tokens, distances, strict=True)
                asked = {token: distance for token, distance in named if distance < math.inf}
                predictions[position] = Prediction(distances=asked)
        return [predictions[position] for position in range(len(requests))]

    def project_all(self, requests: Sequence[Request], *, batch_size: int = 256) -> Tensor:
        """Return the projections of many requests, in their order, of shape (requests, size of the features)."""
        found = {
            position: projection
            for positions, batch in self._batches(requests, batch_size)
            for position, projection in zip(positions, self.model.project(batch), strict=True)
        }
        return torch.stack([found[position] for position in range(len(requests))])

    def _batches(self, requests: Sequence[Request], size: int) -> Iterator[tuple[list[int], Batch]]:
        """Go through the requests without dropout. Those of similar length go together, which is faster."""
        order = sorted(range(len(requests)), key=lambda position: requests[position].input.length)
        device = next(self.model.parameters()).device
        training = self.model.training
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(order), size):
                positions = order[start : start + size]
                yield positions, make_batch([requests[one] for one in positions], self.vocabulary).to(device)
        self.model.train(training)
