"""Tests of the ranking hinge."""

import math

import pytest
import torch

from caspr.objective.hinge import RankingHinge

HINGE = RankingHinge()


@pytest.mark.spec("HINGE-1", "HINGE-4")
def test_a_worked_example() -> None:
    """Right 0.9, wrong 0.5, 0.7 and 1: 0.4 + 0.2. In the second example the right one is nearest, by very little."""
    distances = torch.tensor([[0.9, 0.5, 0.7, 1.0], [1.0, 0.1, 0.101, 1.0]])
    torch.testing.assert_close(HINGE(distances, torch.tensor([0, 1])), torch.tensor([0.6, 0.0]))


@pytest.mark.spec("HINGE-1")
def test_every_wrong_order_is_a_signal() -> None:
    """Both wrong candidates that are too near are pushed away, and the right one is pulled by both."""
    distances = torch.tensor([[0.9, 0.5, 0.7, 1.0]], requires_grad=True)
    HINGE(distances, torch.tensor([0])).sum().backward()
    torch.testing.assert_close(distances.grad, torch.tensor([[2.0, -1.0, -1.0, 0.0]]))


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
    torch.testing.assert_close(loss, torch.tensor([0.1]))
    torch.testing.assert_close(distances.grad, torch.tensor([[1.0, 0.0, -1.0]]))


@pytest.mark.spec("HINGE-5")
def test_a_margin_can_be_asked_for() -> None:
    """Right 0.5, wrong 0.4, 0.6 and 0.8, and a margin of 0.2: 0.3 + 0.1."""
    distances = torch.tensor([[0.5, 0.4, 0.6, 0.8]])
    torch.testing.assert_close(RankingHinge(margin=0.2)(distances, torch.tensor([0])), torch.tensor([0.4]))


@pytest.mark.spec("HINGE-5")
def test_a_negative_margin_is_refused() -> None:
    """It would call a wrong order right."""
    with pytest.raises(ValueError, match="negative"):
        RankingHinge(margin=-0.1)
