from collections.abc import Iterable

import pytest

from caspr.components.chunker import CharacterChunker


class CharacterChunkerTests:
    """Tests specific to the character chunker."""

    chunker = CharacterChunker()

    @pytest.mark.parametrize(
        ("text", "chunks"),
        [
            ("!", ["!"]),
            ("Hello!", ["H", "e", "l", "l", "o", "!"]),
            ("", []),
            ("  ", [" ", " "]),
            (" \t", [" ", "\t"]),
        ],
    )
    def positive_validation_tests(self, text: str, chunks: Iterable[str]) -> None:
        """Checks simple scenarios with a chunker."""
        if list(chunks) != list(self.chunker(text)):
            msg = "Chunker returned unexpected chunks"
            raise ValueError(msg)
