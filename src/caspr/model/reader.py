"""Lets a task read the encoded input.

Spec: specs/model/reader.md
"""

from typing import Protocol, override

from torch import Tensor, nn

from caspr.model.attention import Attention, FeedForward
from caspr.model.batch import Places
from caspr.model.positions import Segments


class Reader(Protocol):
    """Lets tasks that are placed on an encoded input take from it what they need."""

    def __call__(self, tasks: Tensor, task_places: Places, encoded: Tensor, places: Places, /) -> Tensor:
        """Return one vector for every task."""


class AttentionReader(nn.Module):
    """Attention from the tasks to the input. The tasks don't see each other."""

    def __init__(self, *, size: int, layers: int, heads: int, dropout: float, segments: Segments = "numbered") -> None:
        """Make every layer separately, so that none share weights."""
        super().__init__()
        self.layers = nn.ModuleList(
            _Layer(size=size, heads=heads, dropout=dropout, segments=segments) for _ in range(layers)
        )

    @override
    def forward(self, tasks: Tensor, task_places: Places, encoded: Tensor, places: Places) -> Tensor:
        for layer in self.layers:
            tasks = layer(tasks, task_places, encoded, places)
        return tasks


class _Layer(nn.Module):
    def __init__(self, *, size: int, heads: int, dropout: float, segments: Segments) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.attention = Attention(size=size, heads=heads, dropout=dropout, segments=segments)
        self.feed_forward = FeedForward(size=size, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    @override
    def forward(self, tasks: Tensor, task_places: Places, encoded: Tensor, places: Places) -> Tensor:
        tasks = tasks + self.dropout(self.attention(self.norm(tasks), task_places, encoded, places))
        out: Tensor = tasks + self.dropout(self.feed_forward(tasks))
        return out
