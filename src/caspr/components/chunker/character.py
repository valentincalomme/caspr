from collections.abc import Iterable

from caspr.token import Token
from caspr.utils.unicode import extract_character_type

from .abc import Chunker


class CharacterChunker(Chunker):
    """A character chunker is meant to split text into character tokens."""

    @classmethod
    def chunk(cls, text: str) -> Iterable[Token]:
        """Split text into character tokens."""
        return (
            Token(key=extract_character_type(character), value=character)
            for character in text
        )
