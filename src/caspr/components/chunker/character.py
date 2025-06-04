from collections.abc import Iterable
from typing import override

from .base import Chunker


class CharacterChunker(Chunker):
    """A character chunker splits text into individual characters."""

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into individual characters."""
        yield from text + ";"
