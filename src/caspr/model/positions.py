"""Lets attention see where tokens start and end, by rotating vectors.

Spec: specs/model/positions.md
"""

import torch
from torch import Tensor

from caspr.model.batch import Places

SLOWEST = 1000.0  # the slowest pair of numbers turns this much slower than the fastest, as in the pilot


def angles(places: Places, *, size: int) -> Tensor:
    """Return one angle per pair of numbers. The first half follows the start, the second half the end."""
    if size % 4:
        msg = f"the size per head has to be divisible by 4, got {size}"
        raise ValueError(msg)
    speeds = SLOWEST ** -(torch.arange(size // 4, device=places.starts.device) / (size // 4))
    return torch.cat([places.starts[..., None] * speeds, places.ends[..., None] * speeds], dim=-1)


def rotate(vectors: Tensor, by: Tensor) -> Tensor:
    """Turn every pair of numbers by its angle. A pair is one number from each half of the vector."""
    first, second = vectors.chunk(2, dim=-1)
    return torch.cat([first * by.cos() - second * by.sin(), first * by.sin() + second * by.cos()], dim=-1)
