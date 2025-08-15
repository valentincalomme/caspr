import random

import hypothesis.strategies as st
import pytest
from hypothesis import given

from caspr.components.tokenizer import RandomTokenizer


class RandomTokenizerTests:
    """Tests specific to the random tokenizer."""

    @staticmethod
    @pytest.mark.parametrize(
        ("min_length", "max_length"), [(1, 0), (0, 0), (2, 1), (-1, -2), (-2, -1)]
    )
    def test_invalid_initialization(min_length: int, max_length: int) -> None:
        """Check that invalid initializations will raise an error."""
        with pytest.raises(ValueError, match="length"):
            RandomTokenizer(min_length=min_length, max_length=max_length)

    @staticmethod
    @given(text=st.text())
    def idempotence_tests(text: str) -> None:
        """Checks that a random tokenizer is indeed idempotent if the seed is reset."""
        tokenizer = RandomTokenizer(max_length=random.randint(1, max(1, len(text))))
        tokenizer.seed(text)
        chunks = list(tokenizer(text))
        tokenizer.seed(text)

        if list(tokenizer(text)) != chunks:
            msg = "Different chunks are produced from the same string."
            raise ValueError(msg)

    @staticmethod
    @given(text=st.text())
    def large_window_tests(text: str) -> None:
        """Checks what happens when the minimum length is larger than the text."""
        tokenizer = RandomTokenizer(min_length=len(text) + 1, max_length=len(text) + 2)
        chunks = list(tokenizer(text))

        if list(tokenizer(text)) != chunks:
            msg = "Different chunks are produced from the same string."
            raise ValueError(msg)

    @staticmethod
    @given(text=st.text(), length=st.integers(min_value=1))
    def fixed_window_tests(text: str, length: int) -> None:
        """Checks for idempotence when the min and max length are equal."""
        tokenizer = RandomTokenizer(min_length=length, max_length=length)
        chunks = list(tokenizer(text))

        if list(tokenizer(text)) != chunks:
            msg = "Different chunks are produced from the same string."
            raise ValueError(msg)
