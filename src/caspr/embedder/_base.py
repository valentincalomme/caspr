from collections.abc import Sequence
from typing import override

import torch
from torch import nn

from caspr.token import Token
from caspr.vocabulary import Vocabulary


class Embedder(nn.Module):
    """Maps tokens to a continuous space of fixed dimension."""

    __slots__ = ("__embedding", "__size", "__vocabulary")

    def __init__(
        self, size: int = 32, vocabulary: Vocabulary[Token] | None = None
    ) -> None:
        """Initialize a NaiveEmbedder instance."""
        super().__init__()  # Required by PyTorch

        if size <= 0:
            msg = "Invalid embedder size: must be strictly positive."
            raise ValueError(msg)

        self.__size = size
        self.__vocabulary = vocabulary or Vocabulary[Token]()

        # Initialize an embedding module with as many entries as the vocabulary
        self.__embedding = nn.Embedding(
            num_embeddings=1 + len(self.__vocabulary.data),
            embedding_dim=self.size,
        )

    @property
    def size(self) -> int:
        """Dimension of the embeddings returned by the Embedder (e.g., 64)."""
        return self.__size

    @override
    def forward(self, tokens: Sequence[Token]) -> torch.Tensor:
        """Embed tokens based on their unique hash."""
        embeddings: torch.Tensor = self.__embedding(
            torch.LongTensor([
                self.__vocabulary.add(tokens).data.get(token) for token in tokens
            ])
        )
        return embeddings
