"""The right answer has to be nearer than all others, by a margin.

Spec: specs/objective/hinge.md
"""

from typing import Protocol

from torch import Tensor


class Objective(Protocol):
    """Says how wrong the distances are."""

    def __call__(self, distances: Tensor, answers: Tensor, /) -> Tensor:
        """Return one loss per example, from distances of shape (examples, candidates) and the answers as numbers."""


class RankingHinge:
    """Zero once every wrong candidate is further away than the right one by the margin."""

    def __init__(self, *, margin: float) -> None:
        """Take the margin, which has to be more than 0."""
        if margin <= 0:
            msg = f"the margin has to be more than 0, got {margin}"
            raise ValueError(msg)
        self._margin = margin

    def __call__(self, distances: Tensor, answers: Tensor, /) -> Tensor:
        """Average over the wrong candidates. One at infinity was not asked for, and doesn't count."""
        right = distances.gather(1, answers[:, None])
        too_near = (right - distances + self._margin).clamp(min=0).scatter(1, answers[:, None], 0.0)
        return too_near.sum(dim=1) / (distances.isfinite().sum(dim=1) - 1)
