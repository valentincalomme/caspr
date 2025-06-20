import random
from collections.abc import Iterable
from typing import final, override

from pydantic import validate_call

from caspr.components.chunker.base import Chunker
from caspr.components.chunker.errors import InvalidChunkingError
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

    @final
    @override
    def validate(self, text: str, chunks: Iterable[str]) -> None:
        """Validate whether chunks are valid."""
        super().validate(text, chunks := list(chunks))

        # An empty string will not return any chunks
        if len(text) == 0:
            return

        # If the minimum length of a chunk is at least as long as the text itself
        # there should be a single chunk.
        if len(text) <= self.min_length:
            if len(chunks) == 1:
                return
            raise InvalidChunkingError(text=text, chunks=text)

        # Otherwise, we check
        if any(
            len(chunk) < self.min_length or len(chunk) > self.max_length
            for chunk in chunks
        ):
            raise InvalidChunkingError(text=text, chunks=text)
