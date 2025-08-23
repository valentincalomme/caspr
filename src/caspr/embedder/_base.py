from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import override

import torch
from torch import nn

from caspr.token import Token


class Embedder(nn.Module, ABC):
    """Base embedder."""

    __slots__ = ()

    @property
    @abstractmethod
    def out_dim(self) -> int:
        """The dimension of the module's output."""

    @abstractmethod
    def embed(self, token: Token) -> torch.Tensor:
        """Embed a token."""

    @override
    def forward(self, tokens: Iterable[Token]) -> torch.Tensor:
        """Return a tensor with each token embedded."""
        return torch.stack([self.embed(token) for token in tokens])
