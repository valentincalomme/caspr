from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from pydantic import ConfigDict, validate_call
from torch import nn

from caspr.types import StrictlyPositiveInteger

if TYPE_CHECKING:
    import torch

    from caspr.token import Token

    from .vocabulary import Vocabulary as AbstractVocabulary


class Embedder(ABC, nn.Module):
    """Module responsible for representing tokens in the continuous space."""

    @validate_call(config=ConfigDict(strict=True))
    def __init__(
        self,
        size: StrictlyPositiveInteger,
    ) -> None:
        """Initialize an Embedder with a particular dimension.

        Args:
            size (StrictlyPositiveInteger): Dimensionality of the embeddings.
        """
        super().__init__()  # Necessary in PyTorch

        self.__size = size

    @property
    def size(self) -> StrictlyPositiveInteger:
        """Size of the embeddings returned by the Embedder."""
        return self.__size

    @property
    def vocabulary(self) -> AbstractVocabulary[Token]:
        """Hello world."""
        raise NotImplementedError

    @abstractmethod
    def add(self, token: Token) -> None:
        """Adds a token to the vocabulary used by the Embedder.

        If the token already exists in the vocabulary, nothing happens. If the token
        does not exist in the vocabulary, the vocabulary is updated.

        Args:
            token (Token): Token to add to the vocabulary.
        """
        raise NotImplementedError

    @abstractmethod
    def forward(self, token: Token) -> torch.Tensor:
        """Embeds a token into a continuous space."""
        raise NotImplementedError
        raise NotImplementedError
        raise NotImplementedError
