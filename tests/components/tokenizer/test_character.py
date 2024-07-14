import pytest

from caspr.components.tokenizer.character import CharacterTokenizer


class TestCharacterTokenizer:
    """Tests related to the CharacterTokenizer object."""

    def test_bare_init(self) -> None:
        """Ensures that we can instantiate a bare tokenizer."""
        CharacterTokenizer()

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty string"),
            pytest.param(r"\s" * 3, id="multiple whitespaces"),
            pytest.param("Hello world.", id="santity check"),
            pytest.param("I contain emojis 👻", id="santity check"),
        ],
    )
    def test_tokenize(self, text: str) -> None:
        """Check that tokenization happens as expected."""
        tokenizer = CharacterTokenizer()
        tokens = list(tokenizer(text))

        assert len(tokens) == len(text)
        assert all(len(token.value) == 1 for token in tokens)
        assert tokenizer.reconstruct(tokens) == text
