from collections.abc import Iterable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.components.chunker import WordChunker

from .utils import validate_chunking


class TestWordChunker:
    """Tests related to the WordChunker object."""

    @staticmethod
    def test_bare_init() -> None:
        """Ensures that we can instantiate a bare chunker."""
        WordChunker()

    @staticmethod
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("", [], id="empty string"),
            pytest.param(" " * 3, [" ", " ", " "], id="multiple whitespaces"),
            pytest.param(
                "Hello  world.",
                ["Hello", " ", " ", "world", "."],
                id="sanity check",
            ),
            pytest.param(
                "I contain emojis 👻!",
                ["I", " ", "contain", " ", "emojis", " ", "👻", "!"],
                id="emoji",
            ),
        ],
    )
    def test_tokenize(text: str, expected: Iterable[str]) -> None:
        """Check that tokenization happens as expected.

        - There should be as many tokens as there are characters.
        - All tokens should have length 1, since they are characters.
        - Reconstructing the original string should be possible.
        """
        chunks = list(validate_chunking(chunker=WordChunker(), text=text))
        assert chunks == expected

    @staticmethod
    @given(text=st.text())
    def test_tokenize_hypothesis(text: str) -> None:
        """Hypothesis version of the `test_tokenize` test."""
        validate_chunking(chunker=WordChunker(), text=text)
