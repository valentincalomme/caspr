"""Tests of the ranking hinge."""

import math

import pytest
import torch

from caspr.objective.hinge import RankingHinge

HINGE = RankingHinge(margin=0.2)


@pytest.mark.spec("HINGE-1", "HINGE-4")
def test_a_worked_example() -> None:
    """Right 0.5, wrong 0.4 and 0.6: (0.3 + 0.1) / 2. The second example is right by more than the margin."""
    distances = torch.tensor([[0.5, 0.4, 0.6], [1.0, 0.1, 1.0]])
    torch.testing.assert_close(HINGE(distances, torch.tensor([0, 1])), torch.tensor([0.2, 0.0]))


@pytest.mark.spec("HINGE-2")
def test_a_learned_example_no_longer_pulls() -> None:
    """Zero loss and zero gradient, so mastered tasks leave the shared parameters alone."""
    distances = torch.tensor([[0.1, 0.9, 0.8]], requires_grad=True)
    loss = HINGE(distances, torch.tensor([0]))
    loss.sum().backward()
    assert loss.item() == 0
    assert distances.grad is not None
    assert not distances.grad.any()


@pytest.mark.spec("HINGE-3")
def test_a_candidate_that_was_not_asked_for_does_not_count() -> None:
    """The loss is that of the two that were, and the gradient stays a number."""
    distances = torch.tensor([[0.5, math.inf, 0.4]], requires_grad=True)
    loss = HINGE(distances, torch.tensor([0]))
    loss.sum().backward()
    torch.testing.assert_close(loss, torch.tensor([0.3]))
    torch.testing.assert_close(distances.grad, torch.tensor([[1.0, 0.0, -1.0]]))


@pytest.mark.spec("HINGE-5")
@pytest.mark.parametrize("margin", [0.0, -0.1])
def test_a_margin_of_zero_is_refused(margin: float) -> None:
    """Without a margin, all candidates on one point would give no loss either."""
    with pytest.raises(ValueError, match="more than 0"):
        RankingHinge(margin=margin)
