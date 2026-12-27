"""Tests of the ranking hinge."""

import pytest
import torch

from caspr.objective.hinge import RankingHinge

HINGE = RankingHinge(epsilon=0)  # so that the numbers are easy to check


@pytest.mark.spec("HINGE-1", "HINGE-4")
def test_a_worked_example() -> None:
    """Right 0.9 and wrong 0.5, 0.7 and 1. The last comparison holds, also if it had been by very little."""
    nearer, farther = torch.tensor([0.9, 0.9, 0.9, 0.1]), torch.tensor([0.5, 0.7, 1.0, 0.101])
    torch.testing.assert_close(HINGE(nearer, farther), torch.tensor([0.4, 0.2, 0.0, 0.0]))


@pytest.mark.spec("HINGE-1")
def test_every_wrong_order_is_a_full_signal() -> None:
    """Both wrong candidates that are too near are pushed away, and the right one is pulled by both."""
    right = torch.tensor(0.9, requires_grad=True)
    wrong = torch.tensor([0.5, 0.7, 1.0], requires_grad=True)
    HINGE(right.expand(3), wrong).sum().backward()
    torch.testing.assert_close(right.grad, torch.tensor(2.0))
    torch.testing.assert_close(wrong.grad, torch.tensor([-1.0, -1.0, 0.0]))


@pytest.mark.spec("HINGE-2")
def test_what_holds_no_longer_pulls() -> None:
    """Zero loss and zero gradient, so mastered tasks leave the shared parameters alone."""
    nearer = torch.tensor([0.1, 0.1], requires_grad=True)
    loss = HINGE(nearer, torch.tensor([0.9, 0.8]))
    loss.sum().backward()
    assert not loss.any()
    assert nearer.grad is not None
    assert not nearer.grad.any()


@pytest.mark.spec("HINGE-5")
def test_equal_distances_are_not_separated() -> None:
    """They are pulled apart as hard as a clear mistake. A difference larger than epsilon is enough."""
    nearer = torch.tensor([0.5, 0.5, 0.5], requires_grad=True)
    costs = RankingHinge(epsilon=0.01)(nearer, torch.tensor([0.5, 0.505, 0.52]))
    costs.sum().backward()
    torch.testing.assert_close(costs, torch.tensor([0.01, 0.005, 0.0]))
    torch.testing.assert_close(nearer.grad, torch.tensor([1.0, 1.0, 0.0]))


@pytest.mark.spec("HINGE-5")
def test_a_negative_epsilon_is_refused() -> None:
    """It would call a wrong order right."""
    with pytest.raises(ValueError, match="negative"):
        RankingHinge(epsilon=-0.1)
