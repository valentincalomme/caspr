"""Tests of positions and of the attention that uses them."""

import pytest
import torch

from caspr.model.attention import Attention
from caspr.model.batch import Places
from caspr.model.positions import angles, rotate


@pytest.mark.spec("POSITIONS-1")
def test_moving_everything_changes_nothing(places: Places, moved: Places) -> None:
    """Attention sees how far tokens are apart, not where the text begins."""
    attention = Attention(size=16, heads=2, dropout=0.0)
    vectors = torch.randn(1, 4, 16)
    here, there = attention(vectors, places, vectors, places), attention(vectors, moved, vectors, moved)
    torch.testing.assert_close(here, there, atol=1e-5, rtol=1e-5)


@pytest.mark.spec("POSITIONS-2")
def test_start_and_end_each_have_their_own_half() -> None:
    """Changing only the end leaves the angles of the start alone."""
    present = torch.tensor([[True, True]])
    turned = angles(
        Places(starts=torch.tensor([[2, 2]]), ends=torch.tensor([[3, 9]]), present=present),
        size=8,
    )
    assert torch.equal(turned[0, 0, :2], turned[0, 1, :2])
    assert not torch.isclose(turned[0, 0, 2:], turned[0, 1, 2:]).any()


@pytest.mark.spec("POSITIONS-3")
def test_rotating_keeps_the_length(places: Places) -> None:
    """Position turns a vector, and doesn't make it count for more."""
    vectors = torch.randn(1, 4, 8)
    torch.testing.assert_close(rotate(vectors, angles(places, size=8)).norm(dim=-1), vectors.norm(dim=-1))


def test_a_head_that_is_too_small_is_refused(places: Places) -> None:
    """Two numbers per pair, for start and for end, makes at least four."""
    with pytest.raises(ValueError, match="divisible by 4"):
        angles(places, size=6)


def test_a_size_that_does_not_fit_the_heads_is_refused() -> None:
    """Every head gets an equal part."""
    with pytest.raises(ValueError, match="can't be divided over 3 heads"):
        Attention(size=16, heads=3, dropout=0.0)
