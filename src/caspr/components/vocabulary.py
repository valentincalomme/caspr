from __future__ import annotations

import sys
from collections.abc import Callable, Hashable, Mapping
from typing import TYPE_CHECKING, TypeVar

from bidict import BidirectionalMapping, MutableBidirectionalMapping, bidict
from pydantic import ConfigDict, validate_call

from caspr.errors.vocabulary import (
    InvalidVocabularyItemError,
    MaximumSizeExceededError,
    ReindexingError,
)
from caspr.types import PositiveInteger, StrictlyPositiveInteger

if TYPE_CHECKING:
    from collections.abc import Iterator

T = TypeVar("T", bound=Hashable)


class Vocabulary(BidirectionalMapping[T, PositiveInteger]):
    """A vocabulary is a bidirectional mapping between hashable items and integers."""

    @validate_call(config=ConfigDict(strict=True))
    def __init__(
        self,
        *,
        maximum_size: StrictlyPositiveInteger = sys.maxsize,
        items: Mapping[T, PositiveInteger] = {},
        is_item_allowed: Callable[[T], bool] = lambda _: True,
    ) -> None:
        """Initializes Vocabulary with a default out-of-vocabulary token.

        Args:
            maximum_size (StrictlyPositiveInteger): Maximum size. By default, the size
                is sys.maxsize making the vocabulary, practically, infinite.
            items (Mapping[T, PositiveInteger]): Items to populate the vocabulary with. By
                default, the vocabulary is initialized as en empty vocabulary.
            is_item_allowed (Callable[[T], bool], optional): Item validation method.
                By default, all items are allowed, as long as they are of type `T`

        Raises:
            MaximumSizeExceededError: If more items than the maximum size are passed.
        """
        self.__maximum_size = maximum_size
        self.__data: MutableBidirectionalMapping[T, PositiveInteger] = bidict()
        self.__is_item_allowed = is_item_allowed

        if len(items) > self.maximum_size:
            raise MaximumSizeExceededError(self.maximum_size)

        for item, index in items.items():
            self.add(item=item, index=index)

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
    def maximum_size(self) -> StrictlyPositiveInteger:
        """Maximum number of elements in the dictionary."""
        return self.__maximum_size

    @validate_call(config=ConfigDict(strict=True), validate_return=True)
    def add(
        self,
        item: T,
        index: PositiveInteger | None = None,
    ) -> PositiveInteger:
        """Adds an item to the vocabulary and, optionally, explicitly sets its index.

        Args:
            item (T): Item to add to the vocabulary.
            index (PositiveInteger | None): Index to link to the item when adding it.

        Raises:
            InvalidVocabularyItemError: If the item is not allowed in the vocabulary.
            ReindexingError: If we attempt to reindex an item.
            MaximumSizeExceededError: If the vocabulary has reached its maximum size.

        Returns:
            PositiveInteger: The index of the item in the vocabulary.
        """
        if not self.__is_item_allowed(item):
            raise InvalidVocabularyItemError(item)

        # If the item already exists in the vocabulary
        if item in self:
            # We check whether we are trying to reindex it
            if index is not None and self[item] != index:
                raise ReindexingError(item)
            # If not, we can simply return its index
            return self[item]

        # if we've reached the maximum size of the vocabulary, we cannot add the item
        if len(self) == self.maximum_size:
            raise MaximumSizeExceededError(self.maximum_size)

        # If no explicit index is provided, we generate one
        self.__data[item] = index or self.__generate_unused_index()

        return self.__data[item]

    def __generate_unused_index(self) -> int:
        """Generate an index that isn't currently used by any item."""
        # by default, we would like to generate indices incrementally
        if (index := len(self)) not in self.inverse:
            return index

        # In the edge case that the index is taken, we brute-force until we find one
        for potential_index in range(self.maximum_size):
            if potential_index not in self.inverse:
                return potential_index

        # In the even rarer case that this method is called when the vocabulary is full
        # We should throw an error. If the vocabulary isn't full, the loop above will
        # always find an index
        raise MaximumSizeExceededError(self.maximum_size)
