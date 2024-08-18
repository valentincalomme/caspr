from collections.abc import Iterable

from .abc import Chunker


class CharacterChunker(Chunker):
    """A character chunker is meant to split text into character tokens."""

    @staticmethod
    def chunk(text: str) -> Iterable[str]:
        """Split text into character tokens."""
        yield from text
