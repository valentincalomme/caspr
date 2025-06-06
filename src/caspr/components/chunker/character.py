from collections.abc import Iterable
from typing import final, override

from caspr.components.chunker.base import Chunker
from caspr.components.chunker.errors import InvalidChunkingError


class CharacterChunker(Chunker):
    """A character chunker splits text into individual characters."""

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into individual characters."""
        yield from text

    @final
    @override
    def validate(self, text: str, chunks: Iterable[str]) -> None:
        """Validate whether chunks are valid."""
        super().validate(text, chunks := list(chunks))
        if len(chunks) != len(text):
            raise InvalidChunkingError(text=text, chunks=text)
