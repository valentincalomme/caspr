from collections.abc import Iterable

import pytest

from caspr.components.tokenizer.pattern import PatternTokenizer


class PatternTokenizerTests:
    """Tests specific to the pattern tokenizer."""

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
        """Checks simple scenarios with a tokenizer."""
        tokenizer = PatternTokenizer(pattern)
        if list(chunks) != [token.value for token in tokenizer(text)]:
            msg = "Tokenizer returned unexpected chunks"
            raise ValueError(msg)
