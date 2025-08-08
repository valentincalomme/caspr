from collections.abc import Iterable
from typing import override

from caspr.components.tokenizer.base import Tokenizer


class CharacterTokenizer(Tokenizer):
    """A character tokenizer splits text into individual characters."""

    @override
    def chunk(self, text: str) -> Iterable[int]:
        """Split text into individual characters."""
        yield from (1 for _ in text)

    @override
    def validate(self, *, chunk: str, text: str, offset: int) -> None:
        """Ensure that all chunks are indeed characters."""
        if len(chunk) != 1:
            msg = "A character tokenizer must return individual character as chunks"
            raise ValueError(msg)
