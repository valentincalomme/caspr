from collections.abc import Iterable

import pytest

from caspr.components.chunker import WordChunker


class WordChunkerTests:
    """Tests specific to the character chunker."""

    chunker = WordChunker()

    @pytest.mark.parametrize(
        ("text", "chunks"),
        [
            ("", []),
            (" ", [" "]),
            ("  ", [" ", " "]),
            ("\t ", ["\t", " "]),
            ("!", ["!"]),
            ("!!", ["!", "!"]),
            ("Hello!", ["Hello", "!"]),
            ("Hello World!", ["Hello", " ", "World", "!"]),
        ],
    )
    def positive_validation_tests(self, text: str, chunks: Iterable[str]) -> None:
        """Checks simple scenarios with a chunker."""
        if list(chunks) != list(self.chunker(text)):
            msg = "Chunker returned unexpected chunks"
            raise ValueError(msg)
