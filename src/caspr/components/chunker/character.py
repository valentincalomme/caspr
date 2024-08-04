from collections.abc import Iterable

from caspr.enums import TokenKey
from caspr.token import Token

from .abc import Chunker


class CharacterChunker(Chunker):
    """A character chunker is meant to split text into character tokens."""

    def chunk(self, text: str) -> Iterable[Token]:
        """Split text into character tokens."""
        # We can use `model_construct` because validation isn't necessary.
        return (Token(key=TokenKey.CHARACTER, value=x) for x in text)
