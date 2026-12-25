"""Turns tokens without features into vectors.

Spec: specs/model/identity.md
"""

from collections.abc import Sequence
from typing import Protocol, override

import torch
from torch import Tensor, nn
from torch.nn import functional

from caspr.model.batch import TokenIds


class Merge(Protocol):
    """Turns tokens into one vector each, of length 1."""

    def __call__(self, tokens: TokenIds, /) -> Tensor:
        """Return vectors of shape (rows, tokens, size)."""


class SymbolTable(nn.Embedding):
    """One row per symbol. It can grow."""

    def add_copies(self, rows: Sequence[int]) -> None:
        """Add a copy of each of these rows at the end. The weight is a new parameter then."""
        self.weight = nn.Parameter(torch.cat([self.weight.detach(), self.weight.detach()[rows]]))
        self.num_embeddings = len(self.weight)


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
