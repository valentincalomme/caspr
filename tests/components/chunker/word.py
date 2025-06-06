from collections.abc import Iterable

import pytest

from caspr.components.chunker import WordChunker
from caspr.components.chunker.errors import InvalidChunkingError


class WordChunkerTests:
    """Tests specific to the character chunker."""

    chunker = WordChunker()

    @pytest.mark.parametrize(
        ("text", "chunks"),
        [
            ("!", ["!"]),
            ("Hello!", ["Hello!"]),
            ("Hello World!", ["Hello", " ", "World!"]),
        ],
    )
    def positive_validation_tests(self, text: str, chunks: Iterable[str]) -> None:
        """Checks simple scenarios with a chunker."""
        self.chunker.validate(text, chunks)

    @pytest.mark.parametrize(
        ("text", "chunks"),
        [
            ("Hello World", ["Hello ", "World"]),
            ("Hello World", ["Hello", " World"]),
        ],
    )
    def negative_validation_tests(self, text: str, chunks: Iterable[str]) -> None:
        """Checks simple scenarios with a chunker."""
        with pytest.raises(InvalidChunkingError):
            self.chunker.validate(text, chunks)
