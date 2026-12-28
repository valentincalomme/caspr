"""Tests of positions and of the attention that uses them."""

from collections.abc import Sequence

import pytest
import torch
from torch import Tensor

from caspr.model.attention import Attention
from caspr.model.batch import Places
from caspr.model.positions import SegmentBias, Segments, angles, rotate


def place(stretches: Sequence[tuple[int, int]], *, segments: Sequence[int], absent: int = 0) -> Places:
    """One row of places. Every segment has ten characters."""
    table, numbers = torch.tensor([stretches]), torch.tensor([segments])
    return Places(
        starts=table[..., 0],
        ends=table[..., 1],
        segments=numbers,
        offsets=10 * numbers.clamp(min=0),
        present=torch.arange(len(stretches))[None] < len(stretches) - absent,
    )


EVERY_WAY: tuple[Segments, ...] = ("running on", "numbered", "related")
# The first and the third character of one segment, the first of the next two, and a task on everything
TWO_PLACES = [(0, 1), (2, 3), (0, 1), (0, 1), (0, 30)]
IN_SEGMENTS = [0, 0, 1, 2, -1]


@pytest.mark.spec("POSITIONS-1")
@pytest.mark.parametrize("segments", EVERY_WAY)
def test_moving_everything_changes_nothing(places: Places, moved: Places, segments: Segments) -> None:
    """Attention sees how far tokens are apart, not where the text begins."""
    attention = Attention(size=16, heads=2, dropout=0.0, segments=segments)
    vectors = torch.randn(1, 4, 16)
    here, there = (attention(vectors, one, vectors, one, one.present[:, None]) for one in (places, moved))
    torch.testing.assert_close(here, there, atol=1e-5, rtol=1e-5)


@pytest.mark.spec("POSITIONS-2")
@pytest.mark.parametrize("segments", EVERY_WAY)
def test_start_and_end_each_have_their_own_part(segments: Segments) -> None:
    """Changing only the end leaves the angles of the start alone."""
    turned = angles(place([(2, 3), (2, 9)], segments=[0, 0]), size=16, segments=segments)
    each = 3 if segments == "numbered" else 4
    assert torch.equal(turned[0, 0, :each], turned[0, 1, :each])
    assert not torch.isclose(turned[0, 0, each : 2 * each], turned[0, 1, each : 2 * each]).any()


@pytest.mark.spec("POSITIONS-3")
@pytest.mark.parametrize("segments", EVERY_WAY)
def test_rotating_keeps_the_length(places: Places, segments: Segments) -> None:
    """Position turns a vector, and doesn't make it count for more."""
    vectors = torch.randn(1, 4, 8)
    turned = rotate(vectors, angles(places, size=8, segments=segments))
    torch.testing.assert_close(turned.norm(dim=-1), vectors.norm(dim=-1))


@pytest.mark.spec("POSITIONS-4")
def test_running_on_counts_on_over_segments() -> None:
    """The next segment is ten characters further, as if it were the same text."""
    turned = angles(place(TWO_PLACES, segments=IN_SEGMENTS), size=8, segments="running on")
    assert turned[0, :, 0].tolist() == [0, 2, 10, 20, 0]


@pytest.mark.spec("POSITIONS-5")
def test_numbered_segments_all_start_at_zero() -> None:
    """The first characters only differ in the part that follows the number of the segment."""
    turned = angles(place(TWO_PLACES, segments=IN_SEGMENTS), size=16, segments="numbered")[0]
    assert torch.equal(turned[0, :6], turned[2, :6])
    assert turned[:, 6].tolist() == [1, 1, 2, 3, 0]
    assert turned[:, 7].tolist() == pytest.approx([one / 10**0.5 for one in (1, 1, 2, 3, 0)])


@pytest.mark.spec("POSITIONS-6")
def test_related_segments_get_a_preference() -> None:
    """Every head has a number for the same segment, an earlier one, a later one, and for the whole input."""
    bias = SegmentBias(heads=2)
    assert not bias.bias.any()
    with torch.no_grad():
        bias.bias[:] = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    where = place(TWO_PLACES, segments=IN_SEGMENTS)
    table = bias(where, where)
    assert table.shape == (1, 2, 5, 5)
    assert table[0, 0].tolist() == [[1, 1, 3, 3, 4], [1, 1, 3, 3, 4], [2, 2, 1, 3, 4], [2, 2, 2, 1, 4], [4] * 5]
    assert table[0, 1, 0].tolist() == [5, 5, 7, 7, 8]
    assert angles(where, size=8, segments="related")[0, :, 0].tolist() == [0, 2, 0, 0, 0]


@pytest.mark.spec("POSITIONS-6")
def test_a_preference_changes_what_is_read() -> None:
    """With a strong one for the same segment, the others no longer count. What is absent never does."""
    attention = Attention(size=16, heads=2, dropout=0.0, segments="related")
    where = place(TWO_PLACES[:4], segments=[0, 0, 1, 1], absent=1)
    vectors = torch.randn(1, 4, 16)
    other = vectors.clone()
    other[0, 2:] = torch.randn(2, 16)
    absent = vectors.clone()
    absent[0, 3] = torch.randn(16)

    def read(memory: Tensor) -> Tensor:
        first: Tensor = attention(vectors, where, memory, where, where.present[:, None])[0, 0]
        return first

    torch.testing.assert_close(read(vectors), read(absent))
    assert not torch.allclose(read(vectors), read(other))
    assert attention.bias is not None
    with torch.no_grad():
        attention.bias.bias[:, 0] = 100
    torch.testing.assert_close(read(vectors), read(other))


@pytest.mark.parametrize(
    ("segments", "size", "problem"), [("running on", 6, "divisible by 4"), ("numbered", 4, "at least 8")]
)
def test_a_head_that_is_too_small_is_refused(places: Places, segments: Segments, size: int, problem: str) -> None:
    """Two numbers per pair, for start and for end, makes at least four. The number of the segment needs more."""
    with pytest.raises(ValueError, match=problem):
        angles(places, size=size, segments=segments)


def test_a_size_that_does_not_fit_the_heads_is_refused() -> None:
    """Every head gets an equal part."""
    with pytest.raises(ValueError, match="can't be divided over 3 heads"):
        Attention(size=16, heads=3, dropout=0.0)
