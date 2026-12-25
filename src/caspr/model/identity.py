"""Turns tokens without features into vectors.

Spec: specs/model/identity.md
"""

from collections.abc import Sequence
from functools import cache
from hashlib import shake_256
from typing import Protocol, override

import torch
from torch import Tensor, nn
from torch.nn import functional

from caspr.core.vocabulary import ROWS
from caspr.model.batch import TokenIds


class Merge(Protocol):
    """Turns tokens into one vector each, of length 1."""

    def __call__(self, tokens: TokenIds, /) -> Tensor:
        """Return vectors of shape (rows, tokens, size)."""


APART = 1.0  # how much an unknown symbol has of its own: 1 is as much as what it shares, 0 is nothing


class SymbolTable(nn.Embedding):
    """One row per symbol. It can grow.

    A symbol without a row gets the row of what is unknown under its key, moved in a direction of its own.
    """

    @override
    def forward(self, input: Tensor) -> Tensor:
        rows, which = input % ROWS, input // ROWS
        found: Tensor = super().forward(rows)
        if not which.any():
            return found
        return found + self._directions(which)

    def add_copies(self, numbers: Sequence[int]) -> None:
        """Add rows at the end with what these numbers stand for now. The weight is a new parameter then."""
        with torch.no_grad():
            copies = self(torch.tensor(numbers, device=self.weight.device))
        self.weight = nn.Parameter(torch.cat([self.weight.detach(), copies]))
        self.num_embeddings = len(self.weight)

    def set_averages(self, rows: Tensor, targets: Tensor) -> None:
        """Overwrite each target with the average of the rows that belong to it. Other rows stay as they are."""
        with torch.no_grad():
            totals = torch.zeros_like(self.weight).index_add(0, targets, self.weight[rows])
            counts = torch.bincount(targets, minlength=len(self.weight))[:, None]
            self.weight.copy_(torch.where(counts > 0, totals / counts.clamp(min=1), self.weight))

    def _directions(self, which: Tensor) -> Tensor:
        """Return nothing for a symbol with a row, and always the same step for the same unknown symbol."""
        different, where = which.unique(return_inverse=True)
        steps = [_signs(one, self.embedding_dim) if one else [0] * self.embedding_dim for one in different.tolist()]
        directions = torch.tensor(steps, dtype=self.weight.dtype, device=self.weight.device)
        step: float = APART * (2 * self.embedding_dim) ** -0.5  # so that it is as long as a random row
        return step * directions[where]


@cache
def _signs(which: int, count: int) -> list[int]:
    """Return 1s and -1s that look random, the same on every computer."""
    drawn = shake_256(str(which).encode()).digest(count)
    return [1 if byte % 2 else -1 for byte in drawn]


def symbol_table(*, symbols: int, size: int) -> SymbolTable:
    """Give every symbol an embedding of half the size, such that an identity has a length of about 1."""
    if size % 2:
        msg = f"the size has to be even, got {size}"
        raise ValueError(msg)
    embedding = SymbolTable(symbols, size // 2)
    nn.init.normal_(embedding.weight, std=size**-0.5)
    return embedding


def identities(embedding: nn.Embedding, tokens: TokenIds) -> Tensor:
    """Return one vector per distinct token: half of it is the key, the other half the value."""
    return torch.cat([embedding(tokens.keys), embedding(tokens.values)], dim=-1)


class IdentityMerge(nn.Module):
    """The identity, scaled to length 1. For tokens without features."""

    def __init__(self, *, symbols: int, size: int) -> None:
        """Only needs the embeddings of the symbols."""
        super().__init__()
        self.embedding = symbol_table(symbols=symbols, size=size)

    @override
    def forward(self, tokens: TokenIds) -> Tensor:
        if len(tokens.features.tokens):
            msg = "there are tokens with features, and this merge can't use them"
            raise ValueError(msg)
        return functional.normalize(identities(self.embedding, tokens), dim=-1)[tokens.where]
