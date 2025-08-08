from collections.abc import Iterable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.components.tokenizer.window import WindowTokenizer


class RandomTokenizerTests:
    """Tests specific to the random tokenizer."""

    @staticmethod
    @pytest.mark.parametrize(
        ("window_size", "offset", "text", "chunks"),
        [
            (1, 0, "!", ["!"]),
            (1, 0, "Hello!", ["H", "e", "l", "l", "o", "!"]),
            (1, 0, "", []),
            (1, 0, "  ", [" ", " "]),
            (1, 0, " \t", [" ", "\t"]),
            (2, 0, "Hello world!", ["He", "ll", "o ", "wo", "rl", "d!"]),
            (2, 1, "Hello world!", ["H", "el", "lo", " w", "or", "ld", "!"]),
            (100, 0, "Hello", ["Hello"]),
        ],
    )
    def positive_validation_tests(
        window_size: int, offset: int, text: str, chunks: Iterable[str]
    ) -> None:
        """Checks simple scenarios with a tokenizer."""
        tokenizer = WindowTokenizer(window_size=window_size, offset=offset)
        if list(chunks) != [token.value for token in tokenizer(text)]:
            msg = "Tokenizer returned unexpected chunks"
            raise ValueError(msg)

    @staticmethod
    @given(window_size=st.integers(min_value=1))
    def test_valid_initialization(window_size: int) -> None:
        """Check valid initialization values do not raise an error."""
        WindowTokenizer(window_size=window_size)

    @staticmethod
    @pytest.mark.parametrize(("window_size", "offset"), [(0, 0), (-1, 0), (1, 2)])
    def test_invalid_initialization(window_size: int, offset: int) -> None:
        """Check that invalid initializations will raise an error."""
        with pytest.raises(ValueError, match="Invalid"):
            WindowTokenizer(window_size=window_size, offset=offset)
