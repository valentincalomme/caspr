from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import final


class Chunker(ABC):
    """A chunker turns a string into a sequence of chunks/substrings."""

    __slots__ = ()

    def __str__(self) -> str:
        return self.__class__.__name__

    @final
    def __call__(self, text: str) -> Iterable[str]:
        """Split text into chunks/substrings."""
        if len(text) == 0:
            return  # Empty strings never return any chunks

        offset = 0
        for chunk in self.chunk(text):
            self.validate_chunk(chunk, text=text, offset=offset)
            yield chunk
            offset += len(chunk)

        if offset < len(text):
            msg = "Chunks do not cover the whole string"
            raise ValueError(msg)

    @abstractmethod
    def chunk(self, text: str) -> Iterable[str]:
        """Turn text input into an iterable of substrings."""

    def validate_chunk(self, chunk: str, text: str, offset: int) -> None:
        """Validate whether a particular chunk is valid."""
        if text[offset : offset + len(chunk)] != chunk:
            msg = f"{self}: Invalid chunk"
            raise ValueError(msg)
