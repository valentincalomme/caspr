from collections.abc import Iterable
from typing import override

from tokenizers.models import Model as TokenizerModel

from .base import Chunker


class SubwordChunker(Chunker):
    """A subword chunker splits text using, for instance, the BPE algorithm."""

    __slots__ = ("__pre_trained_model",)

    def __init__(self, *, pre_trained_model: TokenizerModel) -> None:
        """Initialize the chunker with a pre-trained tokenization model.

        Args:
            pre_trained_model: Pre-trained tokenization model.
        """
        self.__pre_trained_model = pre_trained_model

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into subword tokens."""
        yield from (token.value for token in self.__pre_trained_model.tokenize(text))  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
