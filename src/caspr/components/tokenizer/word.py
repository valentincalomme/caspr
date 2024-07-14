import re
from collections.abc import Iterable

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

    def tokenize(self, text: str) -> Iterable[Token]:
        """Split text into word tokens by splitting them on whitespaces."""
        for item in WHITESPACE_REGEX.split(text):
            if item.isspace() and not self.__return_whitespaces:
                continue

            yield Token(
                key=TokenType.CHARACTER if item.isspace() else TokenType.WORD,
                value=item,
            )
