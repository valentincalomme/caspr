from collections.abc import Iterable
from typing import final, override

from caspr.components.chunker.errors import InvalidChunkingError
from caspr.components.chunker.pattern import PatternChunker
from caspr.patterns import SPLIT_ON_WHITESPACE_PATTERN


class WordChunker(PatternChunker):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    def __init__(self) -> None:
        super().__init__(pattern=SPLIT_ON_WHITESPACE_PATTERN)

    @final
    @override
    def validate(self, text: str, chunks: Iterable[str]) -> None:
        """Validate whether chunks are valid."""
        super().validate(text, chunks := list(chunks))
        for chunk in chunks:
            if chunk.isspace():
                if len(chunk) != 1:
                    raise InvalidChunkingError(text=text, chunks=text)
            elif any(char.isspace() for char in chunk):
                raise InvalidChunkingError(text=text, chunks=text)
