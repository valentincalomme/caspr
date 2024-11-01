from abc import ABC, abstractmethod
from collections.abc import Iterable

from caspr.token import SpanToken, Token


class Chunker(ABC):
    """
    A chunker is responsible to parse strings into sequences of tokens.

    A chunker has essentially two responsibilities:
    - Splitting the string into substrings (`chunk`)
    - Turning each substring into a concrete Token instance (`build_token`)
    """

    __slots__ = ()

    def __call__(self, text: str) -> Iterable[Token]:
        """Turn text input into an iterable of tokens."""
        yield from (self.build_token(chunk) for chunk in self.chunk(text))

    @abstractmethod
    def chunk(self, text: str) -> Iterable[str]:
        """Turn text input into an iterable of substrings."""

    def build_token(self, /, chunk: str) -> Token:  # noqa: PLR6301
        """Build a token from a string chunk. By default returns a SpanToken."""
        return SpanToken(value=chunk)
