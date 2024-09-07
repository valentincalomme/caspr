from collections.abc import Iterable
from typing import override

from caspr.patterns import SPLIT_ON_WHITESPACE_PATTERN

from .base import Chunker


class WordChunker(Chunker):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into word tokens by splitting them on whitespaces."""
        # Slower than `text.split()` but returns the whitespaces in between
        yield from SPLIT_ON_WHITESPACE_PATTERN.findall(text)
