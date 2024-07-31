from collections.abc import Iterable

from caspr.enums import TokenKey
from caspr.patterns import SPLIT_ON_WHITESPACE_PATTERN
from caspr.token import Token

from .abc import Chunker


class NaiveWordChunker(Chunker):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    def __init__(self, *, return_whitespaces: bool = True) -> None:
        """Initializes a naive word tokenizer.

        Args:
            return_whitespaces (bool): Whether whitespaces should be returned
                as tokens. Defaults to True.
        """
        self.__return_whitespaces = return_whitespaces

    def chunk(self, text: str) -> Iterable[Token]:
        """Split text into word tokens by splitting them on whitespaces.

        Whether whitespaces are returned is controlled by the `return_whitespaces`
        property of the chunker.

        Args:
            text (str): Input string.

        Returns:
            Iterable[Token]: Iterable of tokens.
        """
        # when whitespaces do not need to be returned, `text.split()` is faster than
        # using a regular expression
        if not self.__return_whitespaces:
            (
                Token(key=TokenKey.WORD, value=item, length=len(item))
                for item in text.split()
            )

        return (
            Token(
                # `isspace` is much faster than using a regex
                key=(TokenKey.WHITESPACE if item.isspace() else TokenKey.WORD),
                value=item,
                length=len(item),
            )
            # Slower than `text.split()` but returns the whitespaces in between
            for item in SPLIT_ON_WHITESPACE_PATTERN.findall(text)
        )

    def reconstruct(self, tokens: Iterable[Token]) -> str:
        """Reconstruct the input string given the tokens.

        If the tokenizer excludes whitespaces, we artificially re-ingest whitespaces.
        Note that this might mean that the reconstructed string may not match the
        original one.

        Args:
            tokens (Iterable[Token]): Iterable of tokens.

        Returns:
            str: Reconstructed input string.
        """
        return (" " * (not self.__return_whitespaces)).join(
            token.value for token in tokens
        )
