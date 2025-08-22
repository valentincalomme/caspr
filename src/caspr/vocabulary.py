from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Self

from bidict import bidict

if TYPE_CHECKING:
    from collections.abc import Iterable

    from bidict import BidirectionalMapping, MutableBidirectionalMapping


class Vocabulary[T]:
    """A vocabulary is a bidirectional mapping between hashable items and integers."""

    __slots__ = ("__data", "__max_size")

    def __init__(
        self, data: Iterable[T] | None = None, *, max_size: int | None = None
    ) -> None:
        if max_size is not None and max_size < 1:
            msg = f"{max_size=} must be strictly positive."
            raise ValueError(msg)

        self.__max_size = max_size or sys.maxsize
        self.__data: MutableBidirectionalMapping[T, int] = bidict()

        if data is not None:
            self.add(data)

    def add(self, data: Iterable[T]) -> Self:
        """Adds an item to the vocabulary and/or return its index."""
        for item in data:
            if item in self.data:
                continue

            if not len(self.data) <= self.max_size:
                msg = "Vocabulary reached its maximum size."
                raise ValueError(msg)

            self.__data[item] = len(self.data)

        return self

    @property
    def data(self) -> BidirectionalMapping[T, int]:
        """The vocabulary's data."""
        return self.__data

    @property
    def max_size(self) -> int:
        """The vocabulary's allowed size."""
        return self.__max_size
