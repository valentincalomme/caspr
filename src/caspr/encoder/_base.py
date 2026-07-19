from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, cast, override

from torch import nn

if TYPE_CHECKING:
    from torch import Tensor


class Encoder(nn.Module, ABC):
    """Task-agnostic encoder."""

    def __init__(self, *, in_dim: int, out_dim: int, num_layers: int = 1) -> None:
        super().__init__()

        if invalid_values := [
            name
            for name, value in [
                ("in_dim", in_dim),
                ("out_dim", out_dim),
                ("num_layers", num_layers),
            ]
            if value < 1
        ]:
            msg = f"Invalid ({', '.join(invalid_values)}): must be strictly positive."
            raise ValueError(msg)

        self.__in_dim = in_dim
        self.__out_dim = out_dim
        self.__num_layers = num_layers

    @property
    def in_dim(self) -> int:
        """The encoder's input dimension."""
        return self.__in_dim

    @property
    def out_dim(self) -> int:
        """The encoder's output dimension."""
        return self.__out_dim

    @property
    def num_layers(self) -> int:
        """How many layers the encoder has."""
        return self.__num_layers

    @property
    @abstractmethod
    def encoder(self) -> nn.Module:
        """The internal module used by that encoder."""

    @override
    def forward(self, embeddings: Tensor) -> Tensor:
        return cast("Tensor", self.encoder(embeddings))
