from collections.abc import Sequence
from typing import override

import torch
from torch import nn

from caspr.components.embedder.base import Embedder
from caspr.components.vocabulary import Vocabulary
from caspr.token import Token

DEFAULT = "DEFAULT"


class NaiveEmbedder(Embedder):
    """A naive embedder will embed tokens based on their unique hash.

    It means that any unique combination of key, value, and features will map to a
    different embedding.
    """

    __slots__ = ("__embedding", "__size", "__vocabulary")

    def __init__(self, size: int, vocabulary: Vocabulary[Token] | None = None) -> None:
        """Initialize a NaiveEmbedder instance."""
        super().__init__(size=size)

        self.__vocabulary = vocabulary or Vocabulary[Token]()

        # Initialize an embedding module that has enough items to account for all
        # vocabulary items AND one unknown token per vocabulary.
        self.__embedding = nn.Embedding(
            num_embeddings=1 + len(self.__vocabulary),
            embedding_dim=self.size,
        )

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
