from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import final

from caspr.components.chunker.errors import ChunkingError


class Chunker(ABC):
    """A chunker turns a string into a sequence of chunks/substrings."""

    __slots__ = ()

    def __str__(self) -> str:
        return self.__class__.__name__

    def __call__(self, text: str) -> Iterable[str]:
        """Turn text input into an iterable of tokens."""
        yield from self.chunk(text)

    @abstractmethod
    def chunk(self, text: str) -> Iterable[str]:
        """Turn text input into an iterable of substrings."""

    @final
    @staticmethod
    def validate(text: str, chunks: Iterable[str]) -> None:
        """Validate whether chunks are valid."""
        if "".join(chunks := list(chunks)) != text:
            raise ChunkingError(text=text, chunks=chunks)
