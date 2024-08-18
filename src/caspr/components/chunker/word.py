from collections.abc import Iterable

from caspr.patterns import SPLIT_ON_WHITESPACE_PATTERN

from .abc import Chunker


class WordChunker(Chunker):
    """A naive word tokenizer maps text to word tokens based on whitespaces."""

    def __init__(self, *, return_whitespaces: bool = True) -> None:
        """Initializes a naive word tokenizer.

        Args:
            return_whitespaces (bool): Whether whitespaces should be returned
                as tokens. Defaults to True.
        """
        self.__return_whitespaces = return_whitespaces

    def chunk(self, text: str) -> Iterable[str]:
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
            yield from text.split()

        # Slower than `text.split()` but returns the whitespaces in between
        yield from SPLIT_ON_WHITESPACE_PATTERN.findall(text)
