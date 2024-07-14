from collections.abc import Iterable

from caspr.components.abc.tokenizer import Tokenizer
from caspr.constants import TokenType
from caspr.token import Token


class CharacterTokenizer(Tokenizer):
    """A character tokenizer is meant to split text into character tokens."""

    def tokenize(self, text: str) -> Iterable[Token]:
        """Split text into character tokens."""
        for character in text:
            yield Token(key=TokenType.CHARACTER, value=character)

    def reconstruct(self, tokens: Iterable[Token]) -> str:
        """Reconstruct the input string given an iterable of tokens.

        Args:
            tokens (Iterable[Token]): Iterable of tokens

        Returns:
            str: Reconstructed input string
        """
        return "".join(token.value for token in tokens)
