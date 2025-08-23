from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Self, final, override

import torch
from torch import nn

from caspr.embedder._table import EmbeddingTable
from caspr.token import Token


class Embedder(nn.Module, ABC):
    """Base embedder."""

    __slots__ = ("__optimizer",)

    @final
    def bind_optimizer(self, optimizer: torch.optim.Optimizer) -> Self:
        """Bind an optimizer to the embedding tables to allow the embedder to grow."""
        for table in self.tables:
            table.bind_optimizer(optimizer)

        self.__optimizer = optimizer

        return self

    @property
    @abstractmethod
    def out_dim(self) -> int:
        """The dimension of the module's output."""

    @property
    @abstractmethod
    def tables(self) -> Iterable[EmbeddingTable]:
        """Yields all embedding tables making up the Embedder."""

    @abstractmethod
    def embed(self, token: Token) -> torch.Tensor:
        """Embed a token."""

    @override
    def forward(self, tokens: Iterable[Token]) -> torch.Tensor:
        """Return a tensor with each token embedded."""
        return torch.stack([self.embed(token) for token in tokens])
