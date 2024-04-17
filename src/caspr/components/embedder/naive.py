from typing import TYPE_CHECKING

from torch import nn

from caspr.components import abc

if TYPE_CHECKING:
    from caspr.token import Token

DEFAULT = "DEFAULT"


class NaiveEmbedder(abc.Embedder):
    """Hello world."""

    def __init__(self, size: int) -> None:
        """Initialize a NaiveEmbedder instance."""
        super().__init__(size=size)

        self.embedding = nn.Embedding(num_embeddings=0, embedding_dim=self.size)

    def add(self, token: "Token") -> None:
        """Adds a token to the vocabulary of the NaiveEmbedder."""
        if token not in self.mapping:
            self.mapping[token] = len(self.mapping)
            self.mapping[token] = len(self.mapping)
