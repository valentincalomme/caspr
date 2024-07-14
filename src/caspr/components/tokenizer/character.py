from collections.abc import Sequence

from caspr.components.abc.tokenizer import Tokenizer
from caspr.constants import TokenType
from caspr.token import Token


class CharacterTokenizer(Tokenizer):
    """A character tokenizer is meant to split text into character tokens."""

    def tokenize(self, text: str) -> Sequence[Token]:
        """Split text into character tokens."""
        return [Token(key=TokenType.CHARACTER, value=character) for character in text]

    def reconstruct(self, tokens: Sequence[Token]) -> str:
        """Reconstruct the input string given an iterable of tokens.

        Args:
            tokens (Sequence[Token]): Sequence of tokens

        Returns:
            str: Reconstructed input string
        """
        return "".join(token.value for token in tokens)
