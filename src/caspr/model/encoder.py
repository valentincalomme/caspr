"""Reads the input once, without knowing the task.

Spec: specs/model/encoder.md
"""

from typing import Protocol, override

from torch import Tensor, nn

from caspr.model.attention import Attention, FeedForward
from caspr.model.batch import Places
from caspr.model.positions import Segments


class Encoder(Protocol):
    """Lets the tokens of an input inform each other."""

    def __call__(self, vectors: Tensor, places: Places, /) -> Tensor:
        """Return vectors of the same shape."""


class TransformerEncoder(nn.Module):
    """A standard transformer encoder, in which every token has a start and an end."""

    def __init__(self, *, size: int, layers: int, heads: int, dropout: float, segments: Segments = "numbered") -> None:
        """Make every layer separately, so that none share weights."""
        super().__init__()
        self.layers = nn.ModuleList(
            _Layer(size=size, heads=heads, dropout=dropout, segments=segments) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(size)

    @override
    def forward(self, vectors: Tensor, places: Places) -> Tensor:
        for layer in self.layers:
            vectors = layer(vectors, places)
        encoded: Tensor = self.norm(vectors)
        return encoded


class _Layer(nn.Module):
    def __init__(self, *, size: int, heads: int, dropout: float, segments: Segments) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.attention = Attention(size=size, heads=heads, dropout=dropout, segments=segments)
        self.feed_forward = FeedForward(size=size, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    @override
    def forward(self, vectors: Tensor, places: Places) -> Tensor:
        normed = self.norm(vectors)
        vectors = vectors + self.dropout(self.attention(normed, places, normed, places, places.present[:, None]))
        out: Tensor = vectors + self.dropout(self.feed_forward(vectors))
        return out
