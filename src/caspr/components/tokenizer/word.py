import re
from collections.abc import Sequence

from caspr.components.abc.tokenizer import Tokenizer
from caspr.constants import TokenType
from caspr.token import Token

WHITESPACE_REGEX = re.compile(r"(\s+)")


class NaiveWordTokenizer(Tokenizer):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    def __init__(self, *, return_whitespaces: bool = True) -> None:
        """Initializes a naive word tokenizer.

        Args:
            return_whitespaces (bool): Whether whitespaces should be returned
                as tokens. Defaults to True.
        """
        self.__return_whitespaces = return_whitespaces

    def tokenize(self, text: str) -> Sequence[Token]:
        """Split text into word tokens by splitting them on whitespaces."""
        return [
            Token(
                key=TokenType.CHARACTER if item.isspace() else TokenType.WORD,
                value=item,
            )
            for item in WHITESPACE_REGEX.split(text)
            if (not item.isspace() or self.__return_whitespaces)
        ]

    def reconstruct(self, tokens: Sequence[Token]) -> str:
        """Reconstruct the input string given the tokens.

        If the tokenizer excludes whitespaces, we artificially re-ingest whitespaces.

        Args:
            tokens (Sequence[Token]): Sequence of tokens.

        Returns:
            str: Reconstructed input string.
        """
        return "".join(
            token.value + " " * (not self.__return_whitespaces) for token in tokens
        ).strip()
