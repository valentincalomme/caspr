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

        If `return_whitespaces` is set to False, only non-whitespace strings are returned.

        Args:
            text (str): Input string.

        Returns:
            Iterable[Token]: Iterable of tokens.
        """
        if self.__return_whitespaces:
            return (
                Token(
                    # `isspace` is much faster than using a regex
                    key=(TokenKey.WHITESPACE if item.isspace() else TokenKey.WORD),
                    value=item,
                    length=len(item),
                )
                # Slower than `text.split()` but actually returns the whitespaces in between
                for item in SPLIT_ON_WHITESPACE_PATTERN.findall(text)
            )

        # when whitespaces do not need to be returned, `text.split()` can be used as it's faster
        return (
            Token(key=TokenKey.WORD, value=item, length=len(item))
            for item in text.split()
        )

    def reconstruct(self, tokens: Iterable[Token]) -> str:
        """Reconstruct the input string given the tokens.

        If the tokenizer excludes whitespaces, we artificially re-ingest whitespaces. Note that
        this might mean

        Args:
            tokens (Iterable[Token]): Iterable of tokens.

        Returns:
            str: Reconstructed input string.
        """
        return (" " * (not self.__return_whitespaces)).join(
            token.value for token in tokens
        )
