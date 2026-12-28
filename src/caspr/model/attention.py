"""Attention that knows where tokens start and end, shared by the encoder and the reader."""

from typing import override

import torch
from torch import Tensor, nn
from torch.nn import functional

from caspr.model.batch import Places
from caspr.model.positions import SegmentBias, Segments, angles, rotate


class Attention(nn.Module):
    """Lets one set of placed vectors read another."""

    def __init__(self, *, size: int, heads: int, dropout: float, segments: Segments = "numbered") -> None:
        """Divide the size over the heads. `segments` says how they are told apart, see `positions.py`."""
        super().__init__()
        if size % heads:
            msg = f"the size {size} can't be divided over {heads} heads"
            raise ValueError(msg)
        self.heads = heads
        self.dropout = dropout
        self.segments: Segments = segments
        self.bias = SegmentBias(heads=heads) if segments == "related" else None
        self.query = nn.Linear(size, size)
        self.key = nn.Linear(size, size)
        self.value = nn.Linear(size, size)
        self.out = nn.Linear(size, size)

    @override
    def forward(
        self, vectors: Tensor, places: Places, memory: Tensor, memory_places: Places, visible: Tensor
    ) -> Tensor:
        """Let each vector read what is visible to it: a table of (rows, vectors or 1, vectors in the memory)."""
        query, key, value = (
            self._split(self.query(vectors)),
            self._split(self.key(memory)),
            self._split(self.value(memory)),
        )
        turns, memory_turns = (
            angles(one, size=query.shape[-1], segments=self.segments)[:, None] for one in (places, memory_places)
        )
        seen = visible[:, None]
        if self.bias is not None:
            seen = self.bias(places, memory_places).masked_fill(~seen, -torch.inf)
        read = functional.scaled_dot_product_attention(
            rotate(query, turns),
            rotate(key, memory_turns),
            value,
            attn_mask=seen,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out: Tensor = self.out(read.transpose(1, 2).flatten(2))
        return out

    def _split(self, vectors: Tensor) -> Tensor:
        split: Tensor = vectors.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        return split


class FeedForward(nn.Sequential):
    """Works on every vector by itself."""

    def __init__(self, *, size: int, dropout: float) -> None:
        """Use four times the size in between, as is usual."""
        super().__init__(
            nn.LayerNorm(size), nn.Linear(size, 4 * size), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * size, size)
        )
