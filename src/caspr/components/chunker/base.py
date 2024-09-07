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
        """Turn text input into an iterable of tokens."""
        yield from (self.build_token(chunk) for chunk in self.chunk(text))

    def build_token(self, /, chunk: str) -> Token:  # noqa: PLR6301
        """Build a token from a string chunk."""
        return SpanToken(value=chunk)

    @abstractmethod
    def chunk(self, text: str) -> Iterable[str]:
        """Turn text input into an iterable of tokens."""
