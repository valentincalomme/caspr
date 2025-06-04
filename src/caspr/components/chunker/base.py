from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import final

from caspr.errors import CasprError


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
        chunks = list(chunks)
        if "".join(chunks) != text:
            raise ChunkingError(text=text, chunks=chunks)


class ChunkingError(CasprError):
    """Raise when an exception happens during chunking."""

    def __init__(self, text: str, chunks: Iterable[str]) -> None:
        message = "\nReconstructing the chunks does not yield the original string.\n"
        message += "-" * len(message) + "\n"
        message += f"Original:\n\t{text}\n"
        message += f"Reconstructed:\n\t{''.join(chunks)}\n"
        super().__init__(message)
