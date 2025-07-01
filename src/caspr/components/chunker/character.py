from collections.abc import Iterable
from typing import override

from caspr.components.chunker.base import Chunker


class CharacterChunker(Chunker):
    """A character chunker splits text into individual characters."""

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into individual characters."""
        yield from text

    @override
    def validate_chunk(self, chunk: str, text: str, offset: int) -> None:
        """Ensure that all chunks are indeed characters."""
        if len(chunk) != 1:
            msg = "A character chunker must return individual character as chunks"
            raise ValueError(msg)
        return super().validate_chunk(chunk, text=text, offset=offset)
