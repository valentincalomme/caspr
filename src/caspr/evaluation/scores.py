"""Accuracy, and the scores one gets without a neural network.

Spec: specs/evaluation/scores.md
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, Self

import torch
from torch import Tensor
from torch.nn import functional

from caspr.core.tokens import Token

type TextPair = tuple[str, str]

NEGATIONS: Mapping[str, frozenset[str]] = {
    "en": frozenset({"no", "not", "nobody", "nothing", "none", "without", "n't", "isn't"}),
    "nl": frozenset({"geen", "niet", "niemand", "niets", "zonder"}),
}


def accuracy(given: Sequence[Token], right: Sequence[Token]) -> float:
    """Return the percentage of answers that are right."""
    if not right:
        msg = "there are no answers to score"
        raise ValueError(msg)
    return 100 * sum(one == other for one, other in zip(given, right, strict=True)) / len(right)


class Reference(Protocol):
    """Something simple that answers pairs of texts."""

    def answer(self, pairs: Sequence[TextPair], /) -> list[Token]:
        """Return one answer per pair."""


@dataclass(frozen=True, kw_only=True)
class MostCommonAnswer:
    """Always gives the same answer."""

    token: Token

    @classmethod
    def learn(cls, answers: Sequence[Token]) -> Self:
        """Take the most common answer in training."""
        return cls(token=Counter(answers).most_common(1)[0][0])

    def answer(self, pairs: Sequence[TextPair], /) -> list[Token]:
        """Ignore the texts."""
        return [self.token] * len(pairs)


@dataclass(frozen=True, kw_only=True)
class WordOverlap:
    """A logistic regression on counts of shared words and negations."""

    negations: frozenset[str]
    answers: tuple[Token, ...]
    mean: Tensor
    spread: Tensor
    weights: Tensor

    @classmethod
    def learn(cls, pairs: Sequence[TextPair], answers: Sequence[Token], *, negations: frozenset[str]) -> Self:
        """Find the best weights, with the same light penalty on large ones as scikit-learn has by default."""
        kinds = tuple(sorted(set(answers), key=str))
        counts = _counts(pairs, negations)
        mean, spread = counts.mean(dim=0), counts.std(dim=0, correction=0)
        spread = torch.where(spread > 0, spread, 1.0)
        inputs = _with_constant((counts - mean) / spread)
        right = torch.tensor([kinds.index(answer) for answer in answers])
        weights = torch.zeros(inputs.shape[1], len(kinds), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([weights], max_iter=1000, tolerance_grad=1e-6, line_search_fn="strong_wolfe")

        def loss() -> Tensor:
            optimizer.zero_grad()
            total = functional.cross_entropy(inputs @ weights, right, reduction="sum") + weights[1:].square().sum() / 2
            total.backward()
            return total

        optimizer.step(loss)
        return cls(negations=negations, answers=kinds, mean=mean, spread=spread, weights=weights.detach())

    def answer(self, pairs: Sequence[TextPair], /) -> list[Token]:
        """Return the answer with the highest score for every pair."""
        inputs = _with_constant((_counts(pairs, self.negations) - self.mean) / self.spread)
        return [self.answers[int(best)] for best in (inputs @ self.weights).argmax(dim=1)]


def _with_constant(inputs: Tensor) -> Tensor:
    return torch.cat([torch.ones(len(inputs), 1, dtype=inputs.dtype), inputs], dim=1)


def _counts(pairs: Sequence[TextPair], negations: frozenset[str]) -> Tensor:
    rows = []
    for one, other in pairs:
        first, second = set(one.split()), set(other.split())
        shared = len(first & second)
        overlap = shared / len(first | second)
        negated, also_negated = bool(first & negations), bool(second & negations)
        differ = negated != also_negated
        shares = [shared / len(first), shared / len(second), overlap]
        sizes = [len(first), len(second), len(first - second), len(second - first)]
        rows.append([*shares, *sizes, negated, also_negated, differ, differ * overlap])
    return torch.tensor(rows, dtype=torch.float64)
