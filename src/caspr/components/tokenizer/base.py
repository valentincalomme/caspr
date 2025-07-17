"""Base implementation of a `Tokenizer`."""

from abc import ABC, abstractmethod
from collections.abc import Iterable

from caspr.token import Token


class Tokenizer(ABC):
    """A tokenizer turns a string into a sequence of tokens."""

    __slots__ = ()

    def __call__(self, text: str) -> Iterable[Token]:
        """Turn text input into an iterable of tokens."""
        if len(text) == 0:
            return  # Empty strings never return any tokens
        yield from self.tokenize(text)

    @abstractmethod
    def tokenize(self, text: str) -> Iterable[Token]:
        """Turn text input into an iterable of tokens."""
