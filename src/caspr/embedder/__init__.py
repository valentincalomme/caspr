"""Defines various implementations of the embedder protocol."""

from ._bank import EmbeddingBank
from ._base import Embedder
from ._table import EmbeddingTable

__all__ = ("Embedder", "EmbeddingBank", "EmbeddingTable")
