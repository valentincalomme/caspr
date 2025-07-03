from collections.abc import Iterable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.components.chunker.window import WindowChunker


class RandomChunkerTests:
    """Tests specific to the random chunker."""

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
        """Checks simple scenarios with a chunker."""
        chunker = WindowChunker(window_size=window_size, offset=offset)
        if list(chunks) != list(chunker(text)):
            msg = "Chunker returned unexpected chunks"
            raise ValueError(msg)

    @staticmethod
    @given(window_size=st.integers(min_value=1))
    def test_valid_initialization(window_size: int) -> None:
        """Check valid initialization values do not raise an error."""
        WindowChunker(window_size=window_size)

    @staticmethod
    @pytest.mark.parametrize(("window_size", "offset"), [(0, 0), (-1, 0), (1, 2)])
    def test_invalid_initialization(window_size: int, offset: int) -> None:
        """Check that invalid initializations will raise an error."""
        with pytest.raises(ValueError, match="Invalid"):
            WindowChunker(window_size=window_size, offset=offset)
