"""What should be nearer has to be nearer.

Spec: specs/objective/hinge.md
"""

from typing import Protocol

from torch import Tensor


class Objective(Protocol):
    """Says how wrong the distances are."""

    def __call__(self, nearer: Tensor, farther: Tensor, /) -> Tensor:
        """Return what every comparison costs, from the distance that has to be smaller and the other one."""


class RankingHinge:
    """How much nearer the wrong one is. Zero once the comparison holds."""

    def __init__(self, *, margin: float = 0.0) -> None:
        """Take a margin, if the right one also has to be nearer by some distance."""
        if margin < 0:
            msg = f"the margin can't be negative, got {margin}"
            raise ValueError(msg)
        self._margin = margin

    def __call__(self, nearer: Tensor, farther: Tensor, /) -> Tensor:
        """Compare them one by one. Adding up is left to whoever trains."""
        return (nearer - farther + self._margin).clamp(min=0)
