import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import final

logger = logging.getLogger(__name__)


class Chunker(ABC):
    """A chunker turns a string into a sequence of chunks/substrings."""

    __slots__ = ()

    def __str__(self) -> str:
        return self.__class__.__name__

    @final
    def __call__(self, text: str, *, safe: bool = True) -> Iterable[str]:
        """Split text into chunks/substrings."""
        if len(text) == 0:
            return  # Empty strings never return any chunks

        offset = 0
        for chunk in self.chunk(text):
            if safe:
                self.validate(chunk=chunk, text=text, offset=offset)
            yield chunk
            offset += len(chunk)

        if safe and offset < len(text):
            msg = "Chunks do not cover the whole string"
            raise ValueError(msg)

    @abstractmethod
    def chunk(self, text: str) -> Iterable[str]:
        """Turn text input into an iterable of substrings."""

    @final
    def validate(self, chunk: str, text: str, offset: int) -> None:
        """Validate whether a particular chunk is valid."""
        if text[offset : offset + len(chunk)] != chunk:
            msg = "Invalid chunk"
            raise ValueError(msg)
        self.validate_chunk(chunk=chunk, text=text, offset=offset)

    def validate_chunk(self, chunk: str, text: str, offset: int) -> None:  # noqa: B027
        """Hook allowing subclasses to extend the default chunk validation behaviour."""
