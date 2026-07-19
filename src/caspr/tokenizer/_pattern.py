import re
from typing import TYPE_CHECKING, override

from ._base import Tokenizer

if TYPE_CHECKING:
    from collections.abc import Iterable


class PatternTokenizer(Tokenizer):
    """A pattern tokenizer splits text based on a regular expression pattern."""

    __slots__ = ("__pattern", "__safe")

    def __init__(self, pattern: re.Pattern[str] | str, *, safe: bool = True) -> None:
        """If `safe=True`, the pattern will fallback to matching any character."""
        self.__safe = safe
        self.__pattern = re.compile(pattern)

    @override
    def chunk(self, text: str) -> Iterable[int]:
        """Split text into individual characters."""
        for chunk in self.pattern.findall(text):
            yield len(chunk)

    @property
    def safe(self) -> bool:
        """Whether the tokenizer is safe."""
        return self.__safe

    @property
    def pattern(self) -> re.Pattern[str]:
        """The tokenizer's pattern."""
        if self.safe:
            return re.compile(f"(?:{self.__pattern.pattern}|.)")
        return self.__pattern

    @override
    def __repr__(self) -> str:
        if self.safe:
            return super().__repr__() + f"[safe: {self.__pattern.pattern}]"
        return super().__repr__() + f"[{self.__pattern.pattern}]"
