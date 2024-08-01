from collections.abc import Iterable

from tokenizers.models import Model

from caspr.enums import TokenKey
from caspr.token import Token

from .abc import Chunker


class SubwordChunker(Chunker):
    """A subword chunker splits text using, for instance, the BPE algorithm."""

    def __init__(self, *, pre_trained_model: Model) -> None:
        """Initialize the chunker with a pre-trained tokenization model.

        Args:
            pre_trained_model (Model): Pre-trained tokenization model.
        """
        self.__pre_trained_model = pre_trained_model

    def chunk(self, text: str) -> Iterable[Token]:
        """Split text into subword tokens."""
        return (
            Token(key=TokenKey.SUBWORD, value=x.value, length=len(x.value))
            for x in self.__pre_trained_model.tokenize(text)
        )
