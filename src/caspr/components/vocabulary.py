from __future__ import annotations

import sys
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, TypeVar

from bidict import BidirectionalMapping, MutableBidirectionalMapping, bidict
from pydantic import ConfigDict, validate_call

from caspr.errors import CasprError
from caspr.types import PositiveInteger, StrictlyPositiveInteger

if TYPE_CHECKING:
    from collections.abc import Iterator

T = TypeVar("T", bound=Hashable)


class Vocabulary(BidirectionalMapping[T, PositiveInteger]):
    """A vocabulary is a bidirectional mapping between hashable items and integers."""

    __slots__ = ("__data", "__is_item_allowed", "__maximum_size")

    @validate_call(config=ConfigDict(strict=True, arbitrary_types_allowed=True))
    def __init__(
        self,
        *,
        maximum_size: StrictlyPositiveInteger = sys.maxsize,
        items: BidirectionalMapping[T, PositiveInteger] | None = None,
        is_item_allowed: Callable[[T], bool] = lambda _: True,
    ) -> None:
        """Initializes Vocabulary with a default out-of-vocabulary token.

        Args:
            maximum_size (StrictlyPositiveInteger): Maximum size. By default, the
                maximum size is set to the maximum system integer, to make vocabulary
                practically infinite by default.
            items (BidirectionalMapping[T, PositiveInteger]): Items to populate the
                vocabulary with. By default, the vocabulary is initialized empty.
            is_item_allowed (Callable[[T], bool], optional): Item validation method.
                By default, all items are allowed.

        Raises:
            MaximumSizeExceededError: If more items than the maximum size are passed.
            InvalidVocabularyItemError: If invalid items are added to the vocabulary.
            InvalidVocabularyIndexError: If an invalid index is in the vocabulary.
        """
        items = items or bidict()

        if len(items) > maximum_size:
            raise MaximumSizeExceededError(self.maximum_size)

        self.__maximum_size = maximum_size
        self.__is_item_allowed = is_item_allowed

        # If items are passed, we need to validate them
        for item, index in items.items():
            if not self.__is_item_allowed(item):
                raise InvalidVocabularyItemError(item)
            if index < 0 or index >= len(items):
                message = (
                    f"Invalid index encountered {index=}. A vocabulary with "
                    f"{len(items)} items should only have indices between 0 and "
                    f"{len(items) - 1}"
                )
                raise InvalidVocabularyIndexError(message)

        self.__data: MutableBidirectionalMapping[T, PositiveInteger] = bidict(items)

    def __iter__(self) -> Iterator[T]:
        return iter(self.__data)

    def __len__(self) -> int:
        return len(self.__data)

    def __getitem__(self, item: T) -> PositiveInteger:
        return self.__data[item]

    @property
    def inverse(self) -> BidirectionalMapping[PositiveInteger, T]:
        """Inverse vocabulary where the keys are positive integers."""
        return self.__data.inverse

    @property
    def is_full(self) -> bool:
        """Whether the vocabulary has reached its maximum size."""
        return len(self) == self.maximum_size

    @property
    def maximum_size(self) -> StrictlyPositiveInteger:
        """Maximum number of elements in the dictionary."""
        return self.__maximum_size

    @validate_call(config=ConfigDict(strict=True), validate_return=True)
    def add(
        self,
        item: T,
    ) -> PositiveInteger:
        """Adds an item to the vocabulary and/or return its index.

        Args:
            item (T): Item to add to the vocabulary.

        Raises:
            InvalidVocabularyItemError: If the item is not allowed in the vocabulary.
            MaximumSizeExceededError: If the vocabulary has reached its maximum size.

        Returns:
            PositiveInteger: The index of the item in the vocabulary.
        """
        # If the item already exists in the vocabulary
        if item in self:
            return self[item]

        # Otherwise, we first check whether we are allowed to add it
        if not self.__is_item_allowed(item):
            raise InvalidVocabularyItemError(item)

        # if we've reached the maximum size of the vocabulary, we cannot add the item
        if self.is_full:
            raise MaximumSizeExceededError(self.maximum_size)

        # We incrementally generate indices. The first item gets index 0, then 1, and so
        # on until we reach the maximum size.
        self.__data[item] = len(self)

        return self.__data[item]


class MaximumSizeExceededError(CasprError):
    """Raise when adding an item to a vocabulary that has reached its maximum size."""

    def __init__(self, size: int, /) -> None:
        message = (
            "Attempted to add an item to a vocabulary that has already reached its"
            f" maximum size: {size=}"
        )
        super().__init__(message)


class InvalidVocabularyItemError(CasprError):
    """Raise when attempting to add an invalid item to a vocabulary."""

    def __init__(self, item: Hashable, /) -> None:
        message = f"{item=} is an invalid vocabulary item."
        super().__init__(message)


class InvalidVocabularyIndexError(CasprError):
    """Raise when an index isn't between 0 and the vocabulary size."""
