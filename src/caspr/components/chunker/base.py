from abc import ABC, abstractmethod
from collections.abc import Iterable

from caspr.components.chunker.errors import ChunkingReconstructionError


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

    def validate(self, text: str, chunks: Iterable[str]) -> None:  # noqa: PLR6301
        """Validate whether chunks are valid."""
        if "".join(chunks := list(chunks)) != text:
            raise ChunkingReconstructionError(text=text, chunks=chunks)
