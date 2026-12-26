"""Connects the size of the features with the size of the model, in both directions.

Spec: specs/model/connector.md
"""

from typing import Protocol, override

from torch import Tensor, nn


class Resize(Protocol):
    """Takes vectors from one size to another."""

    def __call__(self, vectors: Tensor, /) -> Tensor:
        """Return as many vectors as came in."""


class Connector(nn.Module):
    """From tokens, as the merge gives them, to what the encoder and the reader work with."""

    def __init__(self, *, features: int, model: int) -> None:
        """One dense layer, also when both sizes are equal."""
        super().__init__()
        self.dense = nn.Linear(features, model)

    @override
    def forward(self, vectors: Tensor) -> Tensor:
        connected: Tensor = self.dense(vectors)
        return connected


class Projector(nn.Module):
    """From what a task has read to the projection, which lies in the same space as the candidates.

    With `limited`, every number of a projection lies between -1 and 1, like those of the candidates.
    """

    def __init__(self, *, model: int, features: int, limited: bool = True) -> None:
        """One dense layer after a normalization."""
        super().__init__()
        self.norm = nn.LayerNorm(model)
        self.dense = nn.Linear(model, features)
        self.limited = limited

    @override
    def forward(self, vectors: Tensor) -> Tensor:
        projections: Tensor = self.dense(self.norm(vectors))
        return projections.tanh() if self.limited else projections
