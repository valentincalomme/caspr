from collections.abc import Iterable
from typing import final, override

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
                self.validate(size=chunk_size, text=text, offset=offset)
            token = self.build_token(size=chunk_size, text=text, offset=offset)
            if token is not None and token.value != "":
                yield token
            offset += chunk_size

        if offset < len(text) and safe:
            msg = "Chunks do not cover the whole string"
            raise ValueError(msg)

    def chunk(self, text: str) -> Iterable[int]:
        """Yield text chunk sizes. By default, individual characters."""
        yield from self.__default_chunk(text)

    def build_token(self, *, size: int, text: str, offset: int) -> Token | None:
        """Create a `Token` object out of a particular text chunk."""
        return self.__default_build_token(size=size, text=text, offset=offset)

    @final
    @staticmethod
    def validate(size: int, text: str, offset: int) -> None:
        """Hook allowing subclasses to extend the default chunk validation behaviour."""
        if not (min(1, len(text)) <= size <= len(text)):
            msg = f"Invalid {size=}. Must be within 1 and the length of the text."
            raise ValueError(msg)

        if not (0 <= offset <= len(text)):
            msg = f"Invalid {offset=}. Must be between 0 and the length of the text."
            raise ValueError(msg)

        if offset + size > len(text):
            msg = "Chunk spanning beyond the text's length."
            raise ValueError(msg)

    @final
    @staticmethod
    def __default_build_token(*, size: int, text: str, offset: int) -> Token | None:
        return Token(text[offset : offset + size])

    @final
    @staticmethod
    def __default_chunk(text: str) -> Iterable[int]:
        for _ in text:
            yield 1

    @override
    def __repr__(self) -> str:
        return type(self).__name__
