"""What should be nearer has to be nearer.

Spec: specs/objective/hinge.md
"""

from typing import Protocol

from torch import Tensor

EPSILON = 0.001  # two distances that differ by less are not told apart


class Objective(Protocol):
    """Says how wrong the distances are."""

    def __call__(self, nearer: Tensor, farther: Tensor, /) -> Tensor:
        """Return what every comparison costs, from the distance that has to be smaller and the other one."""


class RankingHinge:
    """How much nearer the wrong one is. Zero once the two distances are separated in the right order.

    Without an epsilon, two equal distances would give no loss, and a model that gives every input the same place would
    have nothing to learn.
    """

    def __init__(self, *, epsilon: float = EPSILON) -> None:
        """Say from which difference on two distances are separated."""
        if epsilon < 0:
            msg = f"epsilon can't be negative, got {epsilon}"
            raise ValueError(msg)
        self._epsilon = epsilon

    def __call__(self, nearer: Tensor, farther: Tensor, /) -> Tensor:
        """Compare them one by one. Adding up is left to whoever trains."""
        return (nearer - farther + self._epsilon).clamp(min=0)
