"""Turns a token and its features into a vector.

Spec: specs/model/embedder.md
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from caspr.core.tokens import Token
from caspr.core.vocabulary import Vocabulary
from caspr.model.batch import token_ids
from caspr.model.identity import Merge


class TokenEmbedder:
    """A merge together with the vocabulary that belongs to it."""

    def __init__(self, *, merge: Merge, vocabulary: Vocabulary) -> None:
        """Keep both. The vectors change when the merge is trained."""
        self._merge = merge
        self._vocabulary = vocabulary

    def __call__(self, token: Token, /) -> Tensor:
        """Return the vector of one token, of shape (size,)."""
        return self.embed_all([token])[0]

    def embed_all(self, tokens: Sequence[Token]) -> Tensor:
        """Return one vector per token, of shape (tokens, size)."""
        numbers = token_ids([tokens], self._vocabulary)
        if isinstance(self._merge, nn.Module):
            numbers = numbers.to(next(self._merge.parameters(), torch.empty(0)).device)
        return self._merge(numbers)[0]
