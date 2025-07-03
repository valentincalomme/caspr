from collections.abc import Iterable

import pytest

from caspr.components.chunker.pattern import PatternChunker


class PatternChunkerTests:
    """Tests specific to the pattern chunker."""

    @staticmethod
    @pytest.mark.parametrize(
        ("pattern", "text", "chunks"),
        [
            (".", "Hello!", ["H", "e", "l", "l", "o", "!"]),
            ("..", "Hello!", ["He", "ll", "o!"]),
            ("(Hello|.)", "Hello world!", ["Hello", " ", "w", "o", "r", "l", "d", "!"]),
        ],
    )
    def positive_validation_tests(
        pattern: str, text: str, chunks: Iterable[str]
    ) -> None:
        """Checks simple scenarios with a chunker."""
        chunker = PatternChunker(pattern)
        if list(chunks) != list(chunker(text)):
            msg = "Chunker returned unexpected chunks"
            raise ValueError(msg)
