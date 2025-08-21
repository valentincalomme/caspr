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
            num_embeddings=1 + len(self.__vocabulary),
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
            torch.LongTensor(
                [
                    self.__vocabulary.get(token) or self.__vocabulary.add(token)
                    for token in tokens
                ],
            ),
        )
        return embeddings

    def get_index(self, token: Token) -> int:
        """Get a token's index relevant to the embedder.

        There are 3 scenarios:
        - the token exists in the vocabulary and we return its index
        - the token doesn't exist in the vocabulary and we can add

        Args:
            token (Token): _description_

        Returns:
            int: _description_
        """
        if (index := self.__vocabulary.get(token)) is not None:
            return index + 1

        if self.__vocabulary.is_full:
            return 0  # unknown token

        return self.__vocabulary.add(token) + 1
