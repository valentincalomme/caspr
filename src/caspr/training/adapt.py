"""Gives something new a place in a trained model, from a few examples and without training.

Spec: specs/training/adapt.md
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

import torch
from torch import Tensor

from caspr.core.requests import Example, Ranked, Request
from caspr.core.tokens import Token
from caspr.core.vocabulary import Symbol, value_symbol
from caspr.model.batch import token_ids
from caspr.model.merge import GatedMerge, UngroupedMerge
from caspr.model.predictor import Predictor

EDGE = 0.998  # a projection beyond this counts as this, because a new embedding never starts further out either


def place_by_average(predictor: Predictor, examples: Iterable[Example]) -> list[Token]:
    """Give every answer that the model doesn't know yet an embedding, and return these answers.

    The embedding is such that the token, with its features, lies on the average projection of its examples. The model
    is changed in place, but only by the rows that are added.
    """
    merge = predictor.model.merge
    if not isinstance(merge, GatedMerge | UngroupedMerge):
        msg = f"{type(merge).__name__} is not an average, so an embedding can't be worked out from a projection"
        raise TypeError(msg)
    asked: defaultdict[Symbol, list[tuple[Request, Token]]] = defaultdict(list)
    for example in examples:
        for request, target in zip(example.requests(), example.targets, strict=True):
            if isinstance(target.right, Ranked) and not predictor.vocabulary.knows(target.right.answer):
                asked[value_symbol(target.right.answer)].append((request, target.right.answer))
    if not asked:
        msg = "no example has an answer that is new to the model, so there is nothing to place"
        raise ValueError(msg)
    wanted = _averages(predictor, asked)
    merge.embedding.add_copies(predictor.vocabulary.add(asked))
    tokens = [found[0][1] for found in asked.values()]
    _solve(merge, predictor, tokens, torch.atanh(wanted.clamp(-EDGE, EDGE)))
    return tokens


def _averages(predictor: Predictor, asked: Mapping[Symbol, Sequence[tuple[Request, Token]]]) -> Tensor:
    """Return the average projection of every answer, of shape (answers, size)."""
    projections = predictor.project_all([request for found in asked.values() for request, _ in found])
    return torch.stack([own.mean(dim=0) for own in projections.split([len(found) for found in asked.values()])])


def _solve(merge: GatedMerge | UngroupedMerge, predictor: Predictor, tokens: Sequence[Token], wanted: Tensor) -> None:
    """Set the rows of these tokens such that the value half of their vectors, before the tanh, is as wanted.

    Before the tanh, a vector is a weighted average, so every number is a straight line in the same number of each
    embedding. Its height and slopes follow from trying 0 and 1. The tokens are solved together, because one can be a
    feature of another, and through that also of itself.
    """
    table = token_ids([tokens], predictor.vocabulary).to(wanted.device)
    rows = [predictor.vocabulary.value(token) for token in tokens]
    weight, half = merge.embedding.weight, merge.embedding.embedding_dim

    def values() -> Tensor:
        return merge.average(table)[table.where[0], half:]

    with torch.no_grad():
        weight[rows] = 0
        heights, slopes = values(), []
        for row in rows:
            weight[row] = 1
            slopes.append(values() - heights)
            weight[row] = 0
        # One small system per number: which embeddings give the wanted values together
        systems = torch.stack(slopes, dim=1).permute(2, 0, 1)
        solved = torch.linalg.solve(systems, (wanted[:, half:] - heights).T[..., None])
        weight[rows] = solved[..., 0].T
