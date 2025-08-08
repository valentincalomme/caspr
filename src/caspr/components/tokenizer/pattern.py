import re
from collections.abc import Iterable
from typing import override

from caspr.components.tokenizer.base import Tokenizer


class PatternTokenizer(Tokenizer):
    """A pattern tokenizer splits text based on a regular expression pattern."""

    __slots__ = ("__pattern",)

    def __init__(self, pattern: re.Pattern[str] | str) -> None:
        super().__init__()
        self.__pattern = re.compile(pattern)

    def __repr__(self) -> str:
        return super().__str__() + f"[{self.__pattern.pattern}]"

    @override
    def chunk(self, text: str) -> Iterable[int]:
        """Split text into individual characters."""
        for chunk in self.__pattern.findall(text):
            yield len(chunk)

    @override
    def validate(self, *, chunk: str, text: str, offset: int) -> None:
        """Ensure that all chunks are indeed characters."""
        if self.__pattern.match(chunk) is None:
            msg = f"A chunk doesn't match the defined pattern: {self.__pattern.pattern}"
            raise ValueError(msg)
