"""Lets a task read the encoded input, which gives the projection.

Spec: specs/model/reader.md
"""

import math
from typing import Protocol, override

from torch import Tensor, nn
from torch.nn import functional

from caspr.model.attention import Attention, FeedForward
from caspr.model.batch import Places


class Reader(Protocol):
    """Turns tasks that are placed on an encoded input into projections."""

    def __call__(self, tasks: Tensor, task_places: Places, encoded: Tensor, places: Places, /) -> Tensor:
        """Return one vector of length 1 for every task."""


class AttentionReader(nn.Module):
    """Attention from the tasks to the input. The tasks don't see each other."""

    def __init__(self, *, size: int, layers: int, heads: int, dropout: float) -> None:
        """Make every layer separately, so that none share weights."""
        super().__init__()
        self.scale = math.sqrt(size)
        self.layers = nn.ModuleList(_Layer(size=size, heads=heads, dropout=dropout) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, size))

    @override
    def forward(self, tasks: Tensor, task_places: Places, encoded: Tensor, places: Places) -> Tensor:
        tasks = tasks * self.scale
        for layer in self.layers:
            tasks = layer(tasks, task_places, encoded, places)
        return functional.normalize(self.out(tasks), dim=-1)


class _Layer(nn.Module):
    def __init__(self, *, size: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.attention = Attention(size=size, heads=heads, dropout=dropout)
        self.feed_forward = FeedForward(size=size, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    @override
    def forward(self, tasks: Tensor, task_places: Places, encoded: Tensor, places: Places) -> Tensor:
        tasks = tasks + self.dropout(self.attention(self.norm(tasks), task_places, encoded, places))
        out: Tensor = tasks + self.dropout(self.feed_forward(tasks))
        return out
