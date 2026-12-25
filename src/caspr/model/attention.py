"""Attention that knows where tokens start and end, shared by the encoder and the reader."""

from typing import override

from torch import Tensor, nn
from torch.nn import functional

from caspr.model.batch import Places
from caspr.model.positions import angles, rotate


class Attention(nn.Module):
    """Lets one set of placed vectors read another."""

    def __init__(self, *, size: int, heads: int, dropout: float) -> None:
        """Divide the size over the heads."""
        super().__init__()
        if size % heads:
            msg = f"the size {size} can't be divided over {heads} heads"
            raise ValueError(msg)
        self.heads = heads
        self.dropout = dropout
        self.query = nn.Linear(size, size)
        self.key = nn.Linear(size, size)
        self.value = nn.Linear(size, size)
        self.out = nn.Linear(size, size)

    @override
    def forward(self, vectors: Tensor, places: Places, memory: Tensor, memory_places: Places) -> Tensor:
        query, key, value = (
            self._split(self.query(vectors)),
            self._split(self.key(memory)),
            self._split(self.value(memory)),
        )
        size = query.shape[-1]
        read = functional.scaled_dot_product_attention(
            rotate(query, angles(places, size=size)[:, None]),
            rotate(key, angles(memory_places, size=size)[:, None]),
            value,
            attn_mask=memory_places.present[:, None, None],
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
