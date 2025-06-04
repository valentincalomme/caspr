import re
from collections.abc import Iterable
from typing import override

from caspr.components.chunker.base import Chunker


class PatternChunker(Chunker):
    """A pattern chunker splits text based on a regular expression pattern."""

    __slots__ = ("__pattern",)

    def __init__(self, pattern: re.Pattern[str]) -> None:
        super().__init__()
        self.__pattern = pattern

    def __str__(self) -> str:
        return super().__str__() + f"[{self.__pattern.pattern}]"

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into individual characters."""
        yield from self.__pattern.findall(text)
