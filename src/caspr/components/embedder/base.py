from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from pydantic import ConfigDict, validate_call
from torch import nn

from caspr.types import StrictlyPositiveInteger

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from caspr.token import Token


class Embedder(ABC, nn.Module):
    """Module responsible for representing tokens in the continuous space.

    An embedder's only job is to be able to map tokens to a continuous space. It will
    do so, regardless of the token type, meaning that an embedder should be able to
    embed both words or characters. Each particular embedder is responsible for how it
    does this.

    For instance, an embedder may be implemented such that word tokens are embedded by
    making use of the characters present within it.

    An embedder may choose to use the token's features differently. One could use a
    transformer architecture to include all features into the final embedding. Another
    could hash the feature set and map its unique value to an embedding, regardless of
    what the values are.
    """

    __slots__ = ("__size",)

    @validate_call(config=ConfigDict(strict=True))
    def __init__(
        self,
        size: StrictlyPositiveInteger,
    ) -> None:
        """Initialize an Embedder with a particular dimension.

        Args:
            size (StrictlyPositiveInteger): Dimensionality of the embeddings.
        """
        super(nn.Module, self).__init__()  # Required by PyTorch
        self.__size = size

    @property
    def size(self) -> StrictlyPositiveInteger:
        """Size of the embeddings returned by the Embedder (e.g., 64)."""
        return self.__size

    @abstractmethod
    def forward(self, tokens: Sequence[Token]) -> torch.Tensor:
        """Embeds a sequence of N tokens into a [NxH] tensor. (H = embedding size)."""
