from typing import TYPE_CHECKING, override

from caspr.utils.mixins import RandomMixin

from ._base import Tokenizer

if TYPE_CHECKING:
    from collections.abc import Iterable


class RandomTokenizer(RandomMixin, Tokenizer):
    """A random tokenizer splits text into substrings of random lengths."""

    __slots__ = ("__max_length", "__min_length")

    def __init__(
        self, max_length: int, min_length: int = 1, seed: float | str | None = None
    ) -> None:
        super().__init__(seed=seed)

        if not (min_length > 0 and min_length <= max_length and max_length >= 1):
            msg = (
                f"Invalid lengths: {min_length=}, {max_length=}. "
                "Must satisfy: 0 < min, min <= max, and 1 <= max"
            )
            raise ValueError(msg)

        self.__max_length = max_length
        self.__min_length = min_length

    @override
    def chunk(self, text: str) -> Iterable[int]:
        """Split text into individual characters."""
        offset = 0
        while offset < len(text):
            chunk_length = self.random_generator.randint(
                self.min_length, self.max_length
            )
            yield min(chunk_length, len(text) - offset)
            offset += chunk_length

    @property
    def min_length(self) -> int:
        """Minimum length of a chunk."""
        return self.__min_length

    @property
    def max_length(self) -> int:
        """Maximum length of a chunk."""
        return self.__max_length

    @override
    def __repr__(self) -> str:
        return (
            super().__repr__()
            + f"[min_length={self.min_length}, max_length={self.max_length}]"
        )
