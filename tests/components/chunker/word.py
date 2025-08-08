from collections.abc import Iterable

import pytest

from caspr.components.tokenizer import WordTokenizer


class WordTokenizerTests:
    """Tests specific to the character tokenizer."""

    tokenizer = WordTokenizer()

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
        """Checks simple scenarios with a tokenizer."""
        if list(chunks) != [token.value for token in self.tokenizer(text)]:
            msg = "Tokenizer returned unexpected chunks"
            raise ValueError(msg)
