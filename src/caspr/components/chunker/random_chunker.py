import random
from collections.abc import Iterable
from typing import override

from pydantic import validate_call

from caspr.components.chunker.base import Chunker
from caspr.types import StrictlyPositiveInteger


class RandomChunker(Chunker):
    """A random chunker splits text into substrings of random lengths."""

    @validate_call
    def __init__(
        self,
        max_length: StrictlyPositiveInteger,
        min_length: StrictlyPositiveInteger = 1,
        seed: float | str | None = None,
    ) -> None:
        if min_length > max_length:
            msg = f"Invalid lengths: {min_length=} cannot be larger than {max_length=}"
            raise ValueError(msg)

        self.min_length = min_length
        self.max_length = max_length

        self.seed(seed)

    def seed(self, seed: float | str | None = None) -> None:
        """Set, or reset, the seed for this sampler."""
        self.__rnd = random.Random(seed)

    @property
    def random_generator(self) -> random.Random:
        """Random generator used by the sampler."""
        return self.__rnd

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into individual characters."""
        offset = 0

        while offset < len(text):
            chunk_length = self.random_generator.randint(
                self.min_length, self.max_length
            )
            yield text[offset : offset + chunk_length]
            offset += chunk_length
