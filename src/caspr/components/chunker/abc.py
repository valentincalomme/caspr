from abc import ABC, abstractmethod
from collections.abc import Iterable

from caspr.token import SpanToken, Token


class Chunker(ABC):
    """A chunker is responsible to parse strings into sequences of tokens.

    A chunker has essentially two responsibilities:
    - How to split the string into substrings
    - What type of tokens each substring becomes
    """

    __slots__ = ()

    def __call__(self, text: str) -> Iterable[Token]:
        """Turn text input into an iterable of tokens.

        Args:
            text (str): Input text

        Returns:
            Iterable[Token]: An iterable of tokens.
        """
        yield from (SpanToken(value=chunk) for chunk in self.chunk(text))

    @abstractmethod
    def chunk(self, text: str) -> Iterable[str]:
        """Turn text input into an iterable of tokens.

        NOTE: this method isn't meant to be called directly. Instead, use the
            `Chunker` object itself as a callable. This will ensure that potential
            validation or overarching logic can be run.

        Args:
            text (str): Input text

        Returns:
            Iterable[str]: An iterable of substrings.
        """
