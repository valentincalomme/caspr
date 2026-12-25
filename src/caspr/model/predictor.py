"""Answers a request with a trained model.

Spec: specs/model/predictor.md
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from caspr.core.requests import Request
from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import make_batch
from caspr.model.caspr import CasprModel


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
        self._model = model
        self._vocabulary = vocabulary

    def predict(self, request: Request) -> Prediction:
        """Compare the projection with every candidate, without dropout."""
        batch = make_batch([request], self._vocabulary)
        training = self._model.training
        self._model.eval()
        with torch.no_grad():
            distances = self._model(batch)[0].tolist()
        self._model.train(training)
        return Prediction(distances=dict(zip(batch.candidate_tokens, distances, strict=True)))
