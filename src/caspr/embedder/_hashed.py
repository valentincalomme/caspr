from collections.abc import Callable, Hashable
from typing import Self, override

import torch
from torch import nn

from caspr.embedder._base import Embedder
from caspr.embedder._table import EmbeddingTable
from caspr.token import Token


class HashedEmbedder(Embedder):
    """A hashed embedder generates embeddings based on a particular token hash."""

    __slots__ = ("__embeddings", "__hash_func", "__kernel_dim", "__out_dim")

    def __init__(
        self,
        *,
        out_dim: int = 32,
        kernel_dim: int = 32,
        hash_func: Callable[[Token], Hashable] = hash,
        max_size: int | None = None,
    ) -> None:
        super().__init__()

        if out_dim <= 0 or kernel_dim <= 0:
            msg = "Invalid dimensions: must be strictly positive."
            raise ValueError(msg)

        self.__out_dim = out_dim
        self.__hash_func = hash_func

        self.__embeddings = EmbeddingTable(dim=kernel_dim, max_size=max_size)
        self.__dense = nn.Linear(in_features=kernel_dim, out_features=out_dim)

    @property
    @override
    def out_dim(self) -> int:
        """The final embedding's dimension."""
        return self.__out_dim

    @override
    def embed(self, token: Token) -> torch.Tensor:
        """Embed the token based on the result of the hashed function."""
        output: torch.Tensor = self.__dense(
            self.__embeddings(str(self.__hash_func(token)))
        )
        return output

    def bind_optimizer(self, optimizer: torch.optim.Optimizer) -> Self:
        """Binds an optimizer to the embedder."""
        self.__embeddings.bind_optimizer(optimizer)
        return self
