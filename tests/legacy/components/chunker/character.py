from collections.abc import Iterable

import pytest

from caspr.components.tokenizer import Tokenizer


class CharacterTokenizerTests:
    """Tests specific to the character tokenizer."""

    tokenizer = Tokenizer()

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
        """Checks simple scenarios with a tokenizer."""
        if list(chunks) != [token.value for token in self.tokenizer(text)]:
            msg = "Tokenizer returned unexpected chunks"
            raise ValueError(msg)
