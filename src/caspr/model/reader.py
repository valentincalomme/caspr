"""Lets a task read the encoded input.

Spec: specs/model/reader.md
"""

from typing import Protocol, override

import torch
from torch import Tensor, nn

from caspr.model.attention import Attention, FeedForward
from caspr.model.batch import Places
from caspr.model.positions import Segments


class Reader(Protocol):
    """Lets tasks that are placed on an encoded input take from it what they need."""

    def __call__(
        self, tasks: Tensor, task_places: Places, encoded: Tensor, places: Places, visible: Tensor, /
    ) -> Tensor:
        """Return one vector for every task.

        `visible` says what each task can read, as a table of shape (rows, tasks, tokens), or (rows, 1, tokens) if that
        is the same for all of them.
        """


class AttentionReader(nn.Module):
    """Attention from the tasks to the input. The tasks don't see each other."""

    def __init__(self, *, size: int, layers: int, heads: int, dropout: float, segments: Segments = "numbered") -> None:
        """Make every layer separately, so that none share weights."""
        super().__init__()
        self.layers = nn.ModuleList(
            _Layer(size=size, heads=heads, dropout=dropout, segments=segments) for _ in range(layers)
        )

    @override
    def forward(self, tasks: Tensor, task_places: Places, encoded: Tensor, places: Places, visible: Tensor) -> Tensor:
        for layer in self.layers:
            tasks = layer(tasks, task_places, encoded, places, visible)
        return tasks


class MixedReader(nn.Module):
    """Mixes a task with what the encoder made of its place, and then reads without positions.

    Only here to compare with: the task knows its place by what is there, and not by where it is.
    """

    def __init__(self, *, size: int, read: Reader) -> None:
        """Take the reader that comes after mixing."""
        super().__init__()
        self.mix = nn.Linear(2 * size, size)
        self.read = read

    @override
    def forward(self, tasks: Tensor, task_places: Places, encoded: Tensor, places: Places, visible: Tensor) -> Tensor:
        covered = (_covered(task_places, places) & visible).to(encoded.dtype)
        # Nothing is covered if the place comes after the text. Then there is only the task
        there = covered @ encoded / covered.sum(dim=-1, keepdim=True).clamp(min=1)
        mixed = self.mix(torch.cat([tasks, there], dim=-1))
        return self.read(mixed, _nowhere(task_places), encoded, _nowhere(places), visible)


def _covered(tasks: Places, places: Places) -> Tensor:
    """Say which tokens lie inside the place of each task, as a table of shape (rows, tasks, tokens)."""
    everything = tasks.segments[:, :, None] < 0
    same = tasks.segments[:, :, None] == places.segments[:, None]
    inside = (tasks.starts[:, :, None] <= places.starts[:, None]) & (places.ends[:, None] <= tasks.ends[:, :, None])
    return everything | (same & inside)


def _nowhere(places: Places) -> Places:
    """Put every token on the same place, so that attention can't tell them apart by it."""
    zeros = torch.zeros_like(places.starts)
    return Places(starts=zeros, ends=zeros, segments=zeros - 1, offsets=zeros, present=places.present)


class _Layer(nn.Module):
    def __init__(self, *, size: int, heads: int, dropout: float, segments: Segments) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.attention = Attention(size=size, heads=heads, dropout=dropout, segments=segments)
        self.feed_forward = FeedForward(size=size, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    @override
    def forward(self, tasks: Tensor, task_places: Places, encoded: Tensor, places: Places, visible: Tensor) -> Tensor:
        tasks = tasks + self.dropout(self.attention(self.norm(tasks), task_places, encoded, places, visible))
        out: Tensor = tasks + self.dropout(self.feed_forward(tasks))
        return out
