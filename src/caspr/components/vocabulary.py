from __future__ import annotations

import sys
from collections.abc import Hashable
from typing import TYPE_CHECKING, TypeVar, override

from bidict import BidirectionalMapping, bidict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from bidict import MutableBidirectionalMapping

T = TypeVar("T", bound=Hashable)


class Vocabulary(BidirectionalMapping[T, int]):
    """A vocabulary is a bidirectional mapping between hashable items and integers."""

    __slots__ = ("__data", "__is_item_allowed", "__maximum_size")

    def __init__(
        self,
        *,
        maximum_size: int = sys.maxsize,
        items: BidirectionalMapping[T, int] | None = None,
        is_item_allowed: Callable[[T], bool] = lambda _: True,
    ) -> None:
        """Initializes Vocabulary with a default out-of-vocabulary token.

        Args:
            maximum_size (int): Maximum size. By default, the
                maximum size is set to the maximum system integer, to make vocabulary
                practically infinite by default.
            items (BidirectionalMapping[T, int]): Items to populate the
                vocabulary with. By default, the vocabulary is initialized empty.
            is_item_allowed (Callable[[T], bool], optional): Item validation method.
                By default, all items are allowed.

        Raises:
            MaximumSizeExceededError: If more items than the maximum size are passed.
            InvalidVocabularyItemError: If invalid items are added to the vocabulary.
            InvalidVocabularyIndexError: If an invalid index is in the vocabulary.
        """
        if maximum_size < 1:
            msg = f"{maximum_size=} must be larger than 1."
            raise ValueError(msg)

        # Normalize inputs
        items = items or bidict()

        # Set core configuration early
        self.__maximum_size = maximum_size
        self.__is_item_allowed = is_item_allowed

        # Validate inputs
        if len(items) > self.__maximum_size:
            raise MaximumSizeExceededError(self.__maximum_size)

        # Store data
        self.__data: MutableBidirectionalMapping[T, int] = bidict(items)

        self.validate()

    def validate(self) -> None:
        """Validate provided items for allowed-ness and index domain."""
        for item, index in self.items():
            if not self.__is_item_allowed(item):
                raise InvalidVocabularyItemError(item)
            if index >= (size := len(self)) or index < 0:
                message = (
                    f"Invalid index encountered {index=}. A vocabulary with "
                    f"{size} items should only have indices between 0 and {size - 1}"
                )
                raise InvalidVocabularyIndexError(message)

    @override
    def __iter__(self) -> Iterator[T]:
        return iter(self.__data)

    @override
    def __len__(self) -> int:
        return len(self.__data)

    @override
    def __getitem__(self, item: T) -> int:
        return self.__data[item]

    @property
    @override
    def inverse(self) -> BidirectionalMapping[int, T]:
        """Inverse vocabulary where the keys are positive integers."""
        return self.__data.inverse

    @property
    def is_full(self) -> bool:
        """Whether the vocabulary has reached its maximum size."""
        return len(self) == self.maximum_size

    @property
    def maximum_size(self) -> int:
        """Maximum number of elements in the dictionary."""
        return self.__maximum_size

    def add(self, item: T) -> int:
        """Adds an item to the vocabulary and/or return its index.

        Args:
            item (T): Item to add to the vocabulary.

        Raises:
            InvalidVocabularyItemError: If the item is not allowed in the vocabulary.
            MaximumSizeExceededError: If the vocabulary has reached its maximum size.

        Returns:
            int: The index of the item in the vocabulary.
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


class MaximumSizeExceededError(ValueError):
    """Raise when adding an item to a vocabulary that has reached its maximum size."""

    def __init__(self, size: int, /) -> None:
        message = (
            f"Attempted to add an item to a vocabulary that has already reached "
            f"its maximum size: {size=}"
        )
        super().__init__(message)


class InvalidVocabularyItemError(ValueError):
    """Raise when attempting to add an invalid item to a vocabulary."""

    def __init__(self, item: Hashable, /) -> None:
        message = f"{item=} is an invalid vocabulary item."
        super().__init__(message)


class InvalidVocabularyIndexError(ValueError):
    """Raise when an index isn't between 0 and the vocabulary size."""
