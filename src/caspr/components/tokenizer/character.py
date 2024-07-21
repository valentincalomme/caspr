from collections.abc import Iterable

from caspr.enums import TokenType
from caspr.token import Token

from .abc import Tokenizer


class CharacterTokenizer(Tokenizer):
    """A character tokenizer is meant to split text into character tokens."""

    def tokenize(self, text: str) -> Iterable[Token]:
        """Split text into character tokens."""
        return (Token(key=TokenType.CHARACTER, value=x) for x in text)

    def reconstruct(self, tokens: Iterable[Token]) -> str:
        """Reconstruct the input string given an iterable of tokens.

        Args:
            tokens (Iterable[Token]): Iterable of tokens

        Returns:
            str: Reconstructed input string
        """
        return "".join(token.value for token in tokens)
