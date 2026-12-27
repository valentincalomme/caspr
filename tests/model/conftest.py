"""Small things that several tests of the model need."""

from collections.abc import Sequence

import pytest
import torch
from torch import Tensor

from caspr.model.batch import Places


@pytest.fixture(autouse=True)
def fixed_seed() -> None:
    """Every test starts from the same random numbers."""
    torch.manual_seed(0)


def place(stretches: Sequence[tuple[int, int]], *, absent: int = 0) -> Places:
    """One row of places in one segment, of which the last few are only there to fill up."""
    table: Tensor = torch.tensor([stretches])
    present = torch.arange(len(stretches))[None] < len(stretches) - absent
    zeros = torch.zeros_like(present, dtype=torch.long)
    return Places(starts=table[..., 0], ends=table[..., 1], segments=zeros, offsets=zeros, present=present)


@pytest.fixture
def places() -> Places:
    """Three characters and a span that covers them."""
    return place([(0, 1), (1, 2), (2, 3), (0, 3)])


@pytest.fixture
def filled_up() -> Places:
    """The same four places, and two that are absent."""
    return place([(0, 1), (1, 2), (2, 3), (0, 3), (5, 6), (6, 7)], absent=2)


@pytest.fixture
def moved() -> Places:
    """The same four places, seven positions further."""
    return place([(7, 8), (8, 9), (9, 10), (7, 10)])
