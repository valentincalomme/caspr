import itertools
from collections.abc import Iterable
from typing import override

from caspr.components.chunker.base import Chunker
from caspr.errors import CasprError
from caspr.types import PositiveInteger, StrictlyPositiveInteger


class WindowChunker(Chunker):
    """A window chunker is meant to split text into chunks of a particular size.

    For instance, if the window size is defined as `2`, the chunker will return chunks
    of 2 characters at a time. The chunker will always return chunks that can be used to
    reconstruct the original string. This means that the last chunk returned may be
    smaller than the provided window size.

    Whilst a window size of 1 is technically permitted, it is advised to use a
    `CharacterChunker` in these situations, as it would provide the same results with
    improved performance.

    In some scenarios, the user may choose to define an offset, which effectively
    dictates how large the first chunk must be.
    """

    __slots__ = ("__offset", "__window_size")

    def __init__(
        self,
        window_size: StrictlyPositiveInteger,
        offset: PositiveInteger = 0,
    ) -> None:
        """Define a window chunker with a window size and optionally an offset.

        Args:
            window_size: The size of the chunks.
            offset: The size of the first chunk. Defaults to 0.
        """
        if window_size <= 0:
            msg = f"Invalid window size ({window_size=}). Must be > 0."
            raise ValueError(msg)

        self.__window_size = window_size

        if not (0 <= offset <= self.window_size):
            raise InvalidOffsetError(offset, window_size=self.window_size)

        self.__offset = offset

    def __str__(self) -> str:
        args = {"window": self.window_size}
        if self.offset > 0:
            args["offset"] = self.offset

        return (
            super().__str__()
            + "["
            + ", ".join([f"{key}={value}" for key, value in args.items()])
            + "]"
        )

    @property
    def window_size(self) -> StrictlyPositiveInteger:
        """Window size used by the chunker."""
        return self.__window_size

    @property
    def offset(self) -> PositiveInteger:
        """Offset from which to begin chunking."""
        return self.__offset

    @override
    def chunk(self, text: str) -> Iterable[str]:
        """Split text into window spans."""
        if self.__offset > 0:
            yield text[: self.__offset]
        yield from (
            "".join(batch)
            for batch in itertools.batched(
                text[self.__offset :], self.__window_size, strict=False
            )
        )

    @override
    def validate_chunk(self, chunk: str, text: str, offset: int) -> None:
        required_length = (
            self.offset if (offset == 0 and self.offset > 0) else self.window_size
        )

        if len(chunk) != min(required_length, len(text) - offset):
            msg = "Invalid length"
            raise ValueError(msg)

        return super().validate_chunk(chunk, text=text, offset=offset)


class InvalidOffsetError(CasprError, ValueError):
    """Raise when an invalid offset is provided.

    An offset is valid if and only if:
    - It is an integer
    - It is greater or equal than 0
    - It is less than the window size
    """

    def __init__(self, offset: int, /, *, window_size: int) -> None:
        message = f"Invalid {offset=}. Expected a value between 0 and {window_size=}."
        super().__init__(message)
