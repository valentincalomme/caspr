import random
from collections.abc import Iterable
from typing import override

from caspr.components.tokenizer.base import Tokenizer


class RandomTokenizer(Tokenizer):
    """A random tokenizer splits text into substrings of random lengths."""

    __slots__ = ("__max_length", "__min_length", "__rnd", "__seed")

    def __init__(
        self, max_length: int, min_length: int = 1, seed: float | str | None = None
    ) -> None:
        if min_length > max_length:
            msg = f"Invalid lengths: {min_length=} cannot be larger than {max_length=}"
            raise ValueError(msg)
        if min_length <= 0 or max_length <= 0:
            msg = f"Invalid length: {min_length=} and {max_length=} must be positive."
            raise ValueError(msg)

        self.__min_length = min_length
        self.__max_length = max_length

        self.__seed = seed
        self.__rnd = self.seed(seed)

    def seed(self, seed: float | str | None = None) -> random.Random:
        """Set, or reset, the seed for this sampler."""
        self.__seed = seed
        self.__rnd = random.Random(self.__seed)
        return self.__rnd

    @property
    def min_length(self) -> int:
        """Minimum length of a chunk."""
        return self.__min_length

    @property
    def max_length(self) -> int:
        """Maximum length of a chunk."""
        return self.__max_length

    @property
    def random_generator(self) -> random.Random:
        """Random generator used by the sampler."""
        return self.__rnd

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

    @override
    def validate(self, *, chunk: str, text: str, offset: int) -> None:
        if not (
            min(len(text) - offset, self.min_length) <= len(chunk) <= self.max_length
        ):
            msg = "Chunk has invalid length."
            raise ValueError(msg)
