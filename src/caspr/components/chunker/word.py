from collections.abc import Iterable
from typing import override

from caspr.patterns import SPLIT_ON_WHITESPACE_PATTERN

from .abc import Chunker


class WordChunker(Chunker):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    @override
    @staticmethod
    def chunk(text: str) -> Iterable[str]:
        """Split text into word tokens by splitting them on whitespaces.

        Whether whitespaces are returned is controlled by the `return_whitespaces`
        property of the chunker.

        Args:
            text (str): Input string.

        Returns:
            Iterable[Token]: Iterable of tokens.
        """
        # Slower than `text.split()` but returns the whitespaces in between
        yield from SPLIT_ON_WHITESPACE_PATTERN.findall(text)
