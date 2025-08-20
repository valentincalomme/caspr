from collections.abc import Iterable
from typing import override

from caspr.tokenizer import Tokenizer


class WindowTokenizer(Tokenizer):
    """A window tokenizer is meant to split text into fixed-size chunks.

    In some scenarios, the user may choose to define an offset, which effectively
    dictates how large the first chunk must be.
    """

    __slots__ = ("__offset", "__window_size")

    def __init__(
        self,
        window_size: int,
        offset: int = 0,
    ) -> None:
        """Define a window tokenizer with a window size and optionally an offset.

        Args:
            window_size: The size of the chunks.
            offset: The size of the first chunk. Defaults to 0.
        """
        if window_size <= 0:
            msg = f"Invalid window size ({window_size=}). Must be > 0."
            raise ValueError(msg)

        if not (0 <= offset <= window_size):
            msg = f"Invalid {offset=}. Expected a value between 0 and {window_size=}."
            raise ValueError(msg)

        self.__window_size = window_size
        self.__offset = offset

    @override
    def chunk(self, text: str) -> Iterable[int]:
        """Split text into window spans."""
        offset = self.offset

        if offset > 0:
            yield min(offset, len(text))

        while offset < len(text):
            yield min(self.window_size, len(text) - offset)
            offset += self.window_size

    @property
    def window_size(self) -> int:
        """Window size used by the tokenizer."""
        return self.__window_size

    @property
    def offset(self) -> int:
        """Offset from which to begin chunking."""
        return self.__offset

    @override
    def __repr__(self) -> str:
        args = {"window": self.window_size}
        if self.offset > 0:
            args["offset"] = self.offset

        return (
            super().__repr__()
            + "["
            + ", ".join([f"{key}={value}" for key, value in args.items()])
            + "]"
        )
