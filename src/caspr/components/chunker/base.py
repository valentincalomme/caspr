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
        offset = 0
        for chunk_size in self.chunk(text):
            if safe:
                if chunk_size <= 0 or (offset + chunk_size) > len(text):
                    msg = "Invalid chunk size"
                    raise ValueError(msg)

                self.validate(
                    chunk=text[offset : offset + chunk_size],
                    text=text,
                    offset=offset,
                )
            yield text[offset : offset + chunk_size]
            offset += chunk_size

        if safe and offset < len(text):
            msg = "Chunks do not cover the whole string"
            raise ValueError(msg)

    @abstractmethod
    def chunk(self, text: str) -> Iterable[int]:
        """Yields the size of each chunk in the string."""

    def validate(self, chunk: str, text: str, offset: int) -> None:  # noqa: B027
        """Hook allowing subclasses to extend the default chunk validation behaviour."""
