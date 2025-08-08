from collections.abc import Iterable
from typing import final

from caspr.token import Token


class Tokenizer:
    """A tokenizer turns a string into a sequence of Token objects."""

    __slots__ = ()

    @final
    def __call__(self, text: str, *, safe: bool = True) -> Iterable[Token]:
        """Turn text into token objects."""
        offset = 0
        for chunk_size in self.chunk(text):
            if safe:
                self._validate_chunk(chunk_size=chunk_size, text=text, offset=offset)
            token = self.build_token(chunk_size=chunk_size, text=text, offset=offset)
            if token is not None:
                yield token
            offset += chunk_size

        if safe and offset < len(text):
            msg = "Chunks do not cover the whole string"
            raise ValueError(msg)

    def __repr__(self) -> str:
        return type(self).__name__

    def chunk(self, text: str) -> Iterable[int]:  # noqa: PLR6301
        """Yield text chunk sizes. By default, individual characters."""
        for _ in text:
            yield 1

    def build_token(self, *, text: str, offset: int, chunk_size: int) -> Token | None:  # noqa: PLR6301
        """Create a `Token` object out of a particular text chunk.

        Args:
            text (str): the string from which the chunk originates
            offset (int): the chunk's start position in the `text`
            chunk_size (int): the chunk's length

        Returns:
            (Token | None): The resulting token. None if the chunk is to be skipped.
        """
        return Token(text[offset : offset + chunk_size])

    @final
    def _validate_chunk(self, *, chunk_size: int, text: str, offset: int) -> None:
        """Validate whether the `chunk` method yielded a valid chunk."""
        if not (1 <= chunk_size <= len(text)):
            msg = f"Invalid {chunk_size=}"
            raise ValueError(msg)

        if not (0 <= offset <= len(text)):
            msg = f"Invalid {offset=}"
            raise ValueError(msg)

        if offset + chunk_size > len(text):
            msg = "Chunk outside of the text's length."
            raise ValueError(msg)

        self.validate(
            chunk=text[offset : offset + chunk_size],
            text=text,
            offset=offset,
        )

    def validate(self, *, chunk: str, text: str, offset: int) -> None:
        """Hook allowing subclasses to extend the default chunk validation behaviour."""
