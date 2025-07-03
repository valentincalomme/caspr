import re
from collections.abc import Iterable
from typing import override

from caspr.components.chunker.base import Chunker


class PatternChunker(Chunker):
    """A pattern chunker splits text based on a regular expression pattern."""

    __slots__ = ("__pattern",)

    def __init__(self, pattern: re.Pattern[str] | str) -> None:
        super().__init__()
        self.__pattern = re.compile(pattern)

    def __str__(self) -> str:
        return super().__str__() + f"[{self.__pattern.pattern}]"

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into individual characters."""
        yield from self.__pattern.findall(text)

    @override
    def validate_chunk(self, chunk: str, text: str, offset: int) -> None:
        """Ensure that all chunks are indeed characters."""
        if self.__pattern.match(chunk) is None:
            msg = f"A chunk doesn't match the defined pattern: {self.__pattern.pattern}"
            raise ValueError(msg)
        return super().validate_chunk(chunk, text=text, offset=offset)
