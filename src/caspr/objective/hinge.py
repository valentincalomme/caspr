"""The right answer has to be nearer than all others.

Spec: specs/objective/hinge.md
"""

from typing import Protocol

from torch import Tensor


class Objective(Protocol):
    """Says how wrong the distances are."""

    def __call__(self, distances: Tensor, answers: Tensor, /) -> Tensor:
        """Return one loss per example, from distances of shape (examples, candidates) and the answers as numbers."""


class RankingHinge:
    """How much nearer the wrong candidates are than the right one, summed. Zero once the right one is nearest."""

    def __init__(self, *, margin: float = 0.0) -> None:
        """Take a margin, if the right one also has to be nearer by some distance."""
        if margin < 0:
            msg = f"the margin can't be negative, got {margin}"
            raise ValueError(msg)
        self._margin = margin

    def __call__(self, distances: Tensor, answers: Tensor, /) -> Tensor:
        """Sum over the wrong candidates. One at infinity was not asked for, and doesn't count."""
        right = distances.gather(1, answers[:, None])
        too_near = (right - distances + self._margin).clamp(min=0)
        return too_near.scatter(1, answers[:, None], 0.0).sum(dim=1)
