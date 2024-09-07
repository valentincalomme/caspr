import pytest
from hypothesis import given
from hypothesis import strategies as st

from caspr.components.chunker import CharacterChunker

from .utils import validate_chunking


class TestCharacterChunker:
    """Tests related to the CharacterChunker object."""

    @staticmethod
    def test_bare_init() -> None:
        """Ensures that we can instantiate a bare chunker."""
        CharacterChunker()

    @staticmethod
    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty string"),
            pytest.param(" " * 3, id="multiple whitespaces"),
            pytest.param("Hello world.", id="sanity check"),
            pytest.param("I contain emojis 👻", id="emoji"),
        ],
    )
    def test_tokenize(text: str) -> None:
        """Check that tokenization happens as expected.

        - There should be as many tokens as there are characters.
        - All tokens should have length 1, since they are characters.
        - Reconstructing the original string should be possible.
        """
        chunker = CharacterChunker()
        chunks = list(validate_chunking(chunker=chunker, text=text))
        assert len(chunks) == len(text)

    @given(text=st.text())
    def test_tokenize_hypothesis(self, text: str) -> None:
        """Hypothesis version of the `test_tokenize` test."""
        self.test_tokenize(text)
