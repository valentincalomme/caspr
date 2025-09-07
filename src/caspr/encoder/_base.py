from typing import cast, override

import torch
from jaxtyping import Float
from torch import nn


class Encoder(nn.Module):
    """Task-agnostic encoder."""

    __slots__ = ("__encoder", "__in_dim", "__out_dim")

    __encoder: nn.Module

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()

        self.__in_dim = in_dim
        self.__out_dim = out_dim

    @property
    def in_dim(self) -> int:
        """The encoder's input dimension."""
        return self.__in_dim

    @property
    def out_dim(self) -> int:
        """The encoder's output dimension."""
        return self.__out_dim

    @override
    def forward(
        self, embeddings: Float[torch.Tensor, "batch sequence_length in_dim"]
    ) -> Float[torch.Tensor, "batch sequence_length out_dim"]:
        return cast("torch.Tensor", self.__encoder(embeddings))
