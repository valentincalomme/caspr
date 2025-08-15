import re
from collections.abc import Iterable
from typing import override

from caspr.components.tokenizer import Tokenizer


class PatternTokenizer(Tokenizer):
    """A pattern tokenizer splits text based on a regular expression pattern."""

    __slots__ = ("__pattern",)

    def __init__(self, pattern: re.Pattern[str] | str, *, safe: bool = False) -> None:
        pattern = re.compile(pattern).pattern
        self.__pattern = re.compile(f"(?:{pattern}|.)") if safe else re.compile(pattern)

    @override
    def __repr__(self) -> str:
        return super().__repr__() + f"[{self.__pattern.pattern}]"

    @override
    def chunk(self, text: str) -> Iterable[int]:
        """Split text into individual characters."""
        for chunk in self.__pattern.findall(text):
            yield len(chunk)

    @override
    def validate(self, *, chunk: str, text: str, offset: int) -> None:
        """Ensure that all chunks are indeed characters."""
        if self.__pattern.fullmatch(chunk) is None:
            msg = f"{chunk=} doesn't match pattern: {self.__pattern.pattern}"
            raise ValueError(msg)
