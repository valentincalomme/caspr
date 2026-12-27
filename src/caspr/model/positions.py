"""Lets attention see where tokens start and end, by rotating vectors, and in which segment they are.

Spec: specs/model/positions.md
"""

from typing import Literal, override

import torch
from torch import Tensor, nn

from caspr.model.batch import Places

SLOWEST = 1000.0  # the slowest pair of numbers turns this much slower than the fastest
SLOWEST_FOR_SEGMENTS = 10.0  # there are far fewer segments than characters

type Segments = Literal["running on", "numbered", "related"]


def angles(places: Places, *, size: int, segments: Segments) -> Tensor:
    """Return one angle per pair of numbers. One part follows the start, an equal part the end.

    With "running on", a segment goes on counting where the one before it stopped. Otherwise every segment starts at 0,
    and with "numbered" a third part, a quarter of the pairs, follows the number of the segment. What is placed on the
    whole input has number 0, and the first segment 1.
    """
    if size % 4:
        msg = f"the size per head has to be divisible by 4, got {size}"
        raise ValueError(msg)
    pairs = size // 2
    if segments != "numbered":
        offsets = places.offsets if segments == "running on" else 0
        return torch.cat([_turns(one + offsets, pairs // 2, SLOWEST) for one in (places.starts, places.ends)], dim=-1)
    each = pairs * 3 // 8
    if not each:
        msg = f"the size per head has to be at least 8 to number the segments, got {size}"
        raise ValueError(msg)
    own = [_turns(one, each, SLOWEST) for one in (places.starts, places.ends)]
    return torch.cat([*own, _turns(places.segments + 1, pairs - 2 * each, SLOWEST_FOR_SEGMENTS)], dim=-1)


def _turns(numbers: Tensor, pairs: int, slowest: float) -> Tensor:
    speeds = slowest ** -(torch.arange(pairs, device=numbers.device) / pairs)
    return numbers[..., None] * speeds


def rotate(vectors: Tensor, by: Tensor) -> Tensor:
    """Turn every pair of numbers by its angle. A pair is one number from each half of the vector."""
    first, second = vectors.chunk(2, dim=-1)
    return torch.cat([first * by.cos() - second * by.sin(), first * by.sin() + second * by.cos()], dim=-1)


class SegmentBias(nn.Module):
    """Lets every head look more or less at the same segment, an earlier one, a later one, or the whole input.

    Added to how much attention a token gets, before the shares are made. Starts at zero: no preference.
    """

    def __init__(self, *, heads: int) -> None:
        """Make one number per head and per relation."""
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(heads, 4))

    @override
    def forward(self, places: Places, memory: Places) -> Tensor:
        """Return a table of shape (rows, heads, tokens, tokens in the memory)."""
        own, other = places.segments[:, :, None], memory.segments[:, None, :]
        relation = (other < own).long() + 2 * (other > own).long()
        relation = relation.masked_fill((own < 0) | (other < 0), 3)
        return self.bias[:, relation].transpose(0, 1)
