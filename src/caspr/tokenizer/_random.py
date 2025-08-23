import random
from collections.abc import Iterable
from typing import Self, override

from caspr.tokenizer._base import Tokenizer


class RandomTokenizer(Tokenizer):
    """A random tokenizer splits text into substrings of random lengths."""

    __slots__ = ("__max_length", "__min_length", "__rnd", "__seed")

    def __init__(
        self, max_length: int, min_length: int = 1, seed: float | str | None = None
    ) -> None:
        if not (min_length >= 0 and min_length <= max_length and max_length >= 1):
            msg = (
                f"Invalid lengths: {min_length=}, {max_length=}. "
                "Must satisfy: 0 <= min, min <= max, and 1 <= max"
            )
            raise ValueError(msg)

        self.__min_length = min_length
        self.__max_length = max_length

        self.seed(seed)

    @override
    def chunk(self, text: str) -> Iterable[int]:
        """Split text into individual characters."""
        offset = 0
        while offset < len(text):
            chunk_length = self.__rnd.randint(self.min_length, self.max_length)
            yield min(chunk_length, len(text) - offset)
            offset += chunk_length

    def reset(self) -> Self:
        """Resets the tokenizer's random state to its original seed."""
        self.__rnd = random.Random(self.__seed)
        return self

    def seed(self, /, _seed: float | str | None = None) -> Self:
        """Set, or reset, the seed for this sampler."""
        self.__seed = _seed
        return self.reset()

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
            + f"[seed={self.__seed}]"
            + f"[min_length={self.min_length}, max_length={self.max_length}]"
        )
