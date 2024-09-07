from collections.abc import Iterable
from typing import override

from .base import Chunker


class CharacterChunker(Chunker):
    """A character chunker is meant to split text into character tokens."""

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into character tokens."""
        yield from text
