"""Turns tokens without features into vectors.

Spec: specs/model/identity.md
"""

from typing import Protocol, override

import torch
from torch import Tensor, nn
from torch.nn import functional

from caspr.model.batch import TokenIds


class Merge(Protocol):
    """Turns tokens into one vector each, of length 1."""

    def __call__(self, tokens: TokenIds, /) -> Tensor:
        """Return vectors of shape (rows, tokens, size)."""


class IdentityMerge(nn.Module):
    """Half of the vector is the key, the other half the value."""

    def __init__(self, *, symbols: int, size: int) -> None:
        """Give every symbol an embedding of half the size."""
        super().__init__()
        if size % 2:
            msg = f"the size has to be even, got {size}"
            raise ValueError(msg)
        self.embedding = nn.Embedding(symbols, size // 2)
        nn.init.normal_(self.embedding.weight, std=size**-0.5)

    @override
    def forward(self, tokens: TokenIds) -> Tensor:
        identity = torch.cat([self.embedding(tokens.keys), self.embedding(tokens.values)], dim=-1)
        return functional.normalize(identity, dim=-1)
