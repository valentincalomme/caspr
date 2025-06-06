import random

import hypothesis.strategies as st
import pytest
from hypothesis import given

from caspr.components.chunker import RandomChunker


class RandomChunkerTests:
    """Tests specific to the random chunker."""

    @staticmethod
    @pytest.mark.parametrize(
        ("min_length", "max_length"), [(1, 0), (0, 0), (2, 1), (-1, -2), (-2, -1)]
    )
    def test_invalid_initialization(min_length: int, max_length: int) -> None:
        """Check that invalid initializations will raise an error."""
        with pytest.raises(ValueError, match="length"):
            RandomChunker(min_length=min_length, max_length=max_length)

    @staticmethod
    @given(text=st.text())
    def idempotence_tests(text: str) -> None:
        """Checks that a random chunker is indeed idempotent if the seed is reset."""
        chunker = RandomChunker(max_length=random.randint(1, max(1, len(text))))
        chunker.seed(text)
        chunks = list(chunker(text))
        chunker.seed(text)

        if list(chunker(text)) != chunks:
            msg = "Different chunks are produced from the same string."
            raise ValueError(msg)

    @staticmethod
    @given(text=st.text())
    def large_window_tests(text: str) -> None:
        """Checks what happens when the minimum length is larger than the text."""
        chunker = RandomChunker(min_length=len(text) + 1, max_length=len(text) + 2)
        chunks = list(chunker(text))

        if list(chunker(text)) != chunks:
            msg = "Different chunks are produced from the same string."
            raise ValueError(msg)

    @staticmethod
    @given(text=st.text(), length=st.integers(min_value=1))
    def fixed_window_tests(text: str, length: int) -> None:
        """Checks for idempotence when the min and max length are equal."""
        chunker = RandomChunker(min_length=length, max_length=length)
        chunks = list(chunker(text))

        if list(chunker(text)) != chunks:
            msg = "Different chunks are produced from the same string."
            raise ValueError(msg)
